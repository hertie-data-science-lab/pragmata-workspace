"""The LLM judge's endpoint side: one request per item, its answer, its scores, its cache.

Talks to any OpenAI-compatible chat-completions endpoint over plain HTTP. What it is strict
about, because each is a way for a judge's numbers to be quietly wrong:

- **An answer is parsed or it is a failure.** The reply must be the JSON object the schema
  asked for, every label answered with one of the two UI options. Anything else is asked
  again and then recorded as a failure - never repaired, guessed or dropped.
- **A score is a token probability or it is absent.** P(yes) is read from the logprobs at
  the token where each label's answer starts: p(yes) / (p(yes) + p(no)) over the
  alternatives the endpoint returned there. Where the endpoint returns no logprobs there is
  no score; a confidence the model reports about itself is never used in its place.
- **Nothing is paid for twice.** Every finished item is appended to a per-run cache as it
  completes, so an interrupted run continues and a re-run only asks for what is missing.

The token-position logic has been exercised against a mock server only (tests/eval/). How a
real tokeniser splits the answer, and what vLLM reports as alternatives under structured
output, must be re-checked on the first live run - see docs/synthetic-evaluators.md.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))

import judge_prompt as jp

# HTTP statuses worth asking again for: the request was fine and the endpoint was not.
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
# Statuses that mean the run itself is misconfigured - wrong key, wrong URL, wrong model id.
# Every item would fail the same way, so the run stops instead of recording them one by one.
FATAL_STATUS = frozenset({401, 403, 404})
BACKOFF_BASE_S = 1.0
BACKOFF_CAP_S = 30.0
RAW_KEPT_CHARS = 2000


class MalformedOutput(ValueError):
    """The endpoint answered, but not with the object the schema asked for."""


class ItemRejected(RuntimeError):
    """The endpoint refused this request and asking again would not change that."""


class TransportFailed(RuntimeError):
    """The endpoint could not be reached, or kept failing, through every attempt."""


def endpoint(config: SimpleNamespace) -> tuple[str, dict[str, str]]:
    """(chat-completions URL, headers) from the environment variables a judge config names.

    The config carries the NAMES only, so no endpoint or key is ever committed. The key is
    optional because a self-hosted vLLM server is commonly started without one.
    """
    base_url = os.environ.get(config.base_url_env, "").strip()
    if not base_url:
        raise SystemExit(
            f"{config.base_url_env} is unset - judge {config.name!r} reads its endpoint's "
            "base URL from it (set it in .env, including the /v1 path)."
        )
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get(config.api_key_env, "").strip()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return base_url.rstrip("/") + "/chat/completions", headers


def request_payload(
    config: SimpleNamespace, system: str, user: str, schema: dict
) -> dict:
    """The request body for one item. A config key set to null is left out entirely."""
    payload: dict = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "annotation", "strict": True, "schema": schema},
        },
    }
    for key in ("temperature", "seed", "max_tokens"):
        if getattr(config, key) is not None:
            payload[key] = getattr(config, key)
    if config.logprobs:
        payload["logprobs"] = True
        if config.top_logprobs is not None:
            payload["top_logprobs"] = config.top_logprobs
    payload.update(config.extra_body)
    return payload


def post(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    payload: dict,
    config: SimpleNamespace,
    sleep=time.sleep,
) -> tuple[dict, int]:
    """POST one request, backing off and retrying what is worth retrying.

    Returns (response body, attempts made). Exponential backoff with jitter, honouring a
    numeric Retry-After. Raises TransportFailed once the attempts are spent, ItemRejected
    for a refusal that is about this request, and SystemExit for one that is about the run.
    """
    last = "no attempt made"
    for attempt in range(1, config.max_attempts + 1):
        wait = min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2 ** (attempt - 1))
        try:
            response = client.post(
                url, headers=headers, json=payload, timeout=config.request_timeout_s
            )
        except httpx.HTTPError as exc:
            last = f"{type(exc).__name__}: {exc}"
        else:
            if response.status_code == 200:
                return response.json(), attempt
            detail = response.text[:300].replace("\n", " ")
            last = f"HTTP {response.status_code}: {detail}"
            if response.status_code in FATAL_STATUS:
                raise SystemExit(
                    f"the judge endpoint refused the run ({last}).\n"
                    f"  Check {config.base_url_env}, {config.api_key_env} and the model id "
                    f"{config.model!r}."
                )
            if response.status_code not in RETRYABLE_STATUS:
                raise ItemRejected(last)
            retry_after = response.headers.get("retry-after", "")
            if retry_after.replace(".", "", 1).isdigit():
                wait = min(BACKOFF_CAP_S, float(retry_after))
        if attempt < config.max_attempts:
            sleep(wait * (0.5 + random.random() / 2))
    raise TransportFailed(f"{config.max_attempts} attempt(s) failed; last: {last}")


# --- the answer ---------------------------------------------------------------------------


def parse_answer(
    content: str | None,
    labels: tuple[str, ...],
    ui: SimpleNamespace,
    *,
    reasoning: bool,
) -> dict[str, int]:
    """The labels in a reply, as 0/1 - or MalformedOutput. Nothing is inferred.

    The reply must be exactly the object the schema describes: the task's labels (after the
    reasoning field, where that variant is on), each answered with one of the two UI
    options. Case and surrounding whitespace are the only tolerance - a model that answers
    "ja" under a schema that says "Ja" has still answered, while one that wraps the object
    in prose, omits a label or invents a third option has not.
    """
    try:
        answer = json.loads(content or "")
    except json.JSONDecodeError as exc:
        raise MalformedOutput(f"not JSON: {exc}") from exc
    if not isinstance(answer, dict):
        raise MalformedOutput("not a JSON object")
    expected = ([jp.REASONING_FIELD] if reasoning else []) + list(labels)
    if sorted(answer) != sorted(expected):
        raise MalformedOutput(
            f"fields {sorted(answer)} are not the expected {sorted(expected)}"
        )
    options = {ui.yes.casefold(): 1, ui.no.casefold(): 0}
    parsed = {}
    for label in labels:
        value = answer[label]
        key = value.strip().casefold() if isinstance(value, str) else None
        if key not in options:
            raise MalformedOutput(f"{label} is {value!r}, not {ui.yes!r} or {ui.no!r}")
        parsed[label] = options[key]
    return parsed


def _token_bytes(entry: dict) -> bytes:
    """A logprob entry's token as bytes - the endpoint's own bytes where it gives them.

    The decoded `token` string is not reliable for offsets: a multi-byte character split
    across two tokens decodes to replacement characters on each side.
    """
    if entry.get("bytes") is not None:
        return bytes(entry["bytes"])
    return entry.get("token", "").encode("utf-8")


def _class_of(remainder: bytes, yes: str, no: str) -> str | None:
    """Which answer a token continues into, from where the answer starts within it."""
    text = remainder.decode("utf-8", errors="ignore").strip().strip('"').casefold()
    if not text:
        return None
    for name, word in (("yes", yes.casefold()), ("no", no.casefold())):
        if word.startswith(text) or text.startswith(word):
            return name
    return None


def label_probabilities(
    tokens: list[dict], labels: tuple[str, ...], ui: SimpleNamespace
) -> dict[str, float | None]:
    """P(yes) per label from the reply's token logprobs; None where it cannot be read.

    For each label the answer-token position is the token holding the first character of
    the label's value - found in the text the tokens themselves spell, not by assuming how
    a tokeniser splits `"label": "Ja"`. At that position every returned alternative that
    begins one of the two answers (after the same lead-in the chosen token has, e.g. an
    opening quote) adds its probability to that answer's mass, and
    P(yes) = p(yes) / (p(yes) + p(no)).

    The LAST occurrence of each label's key is used: in the reasoning variant the free-text
    field comes first and could quote a key, while the real one always follows it.
    """
    pieces = [_token_bytes(entry) for entry in tokens]
    text = b"".join(pieces)
    starts = []
    offset = 0
    for piece in pieces:
        starts.append(offset)
        offset += len(piece)

    result: dict[str, float | None] = {}
    for label in labels:
        result[label] = None
        matches = list(
            re.finditer(rb'"' + re.escape(label.encode()) + rb'"\s*:\s*"', text)
        )
        if not matches:
            continue
        value_start = matches[-1].end()
        index = next(
            (
                i
                for i, start in enumerate(starts)
                if start <= value_start < start + len(pieces[i])
            ),
            None,
        )
        if index is None:
            continue
        lead_in = pieces[index][: value_start - starts[index]]
        entry = tokens[index]
        alternatives = list(entry.get("top_logprobs") or [])
        if not any(_token_bytes(a) == pieces[index] for a in alternatives):
            alternatives.append(entry)
        mass = {"yes": 0.0, "no": 0.0}
        for alternative in alternatives:
            piece = _token_bytes(alternative)
            if not piece.startswith(lead_in):
                continue
            answer = _class_of(piece[len(lead_in) :], ui.yes, ui.no)
            if answer is not None and alternative.get("logprob") is not None:
                mass[answer] += math.exp(alternative["logprob"])
        total = mass["yes"] + mass["no"]
        if total > 0:
            result[label] = mass["yes"] / total
    return result


# --- one item -----------------------------------------------------------------------------


def judge_item(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    config: SimpleNamespace,
    payload: dict,
    labels: tuple[str, ...],
    ui: SimpleNamespace,
    sleep=time.sleep,
) -> dict:
    """Ask for one item's labels; return its result record, answered or failed.

    A reply that does not parse is asked for again, up to `max_attempts` requests; the
    request and the model are unchanged, so at temperature 0 this mostly guards against a
    truncated or interrupted reply rather than hoping for a different answer. What is left
    after that is recorded as a failure with the reply that caused it.
    """
    record: dict = {"status": "failed", "requests": 0}
    for _ in range(config.max_attempts):
        try:
            body, attempts = post(client, url, headers, payload, config, sleep)
        except (ItemRejected, TransportFailed) as exc:
            transport = isinstance(exc, TransportFailed)
            record["requests"] += config.max_attempts if transport else 1
            record["error_kind"] = "transport" if transport else "rejected"
            record["error"] = str(exc)
            break
        record["requests"] += attempts
        choice = (body.get("choices") or [{}])[0]
        content = (choice.get("message") or {}).get("content")
        record["model_returned"] = body.get("model")
        record["usage"] = body.get("usage")
        record["raw"] = (content or "")[:RAW_KEPT_CHARS]
        try:
            if choice.get("finish_reason") == "length":
                raise MalformedOutput("reply cut off at max_tokens")
            answers = parse_answer(content, labels, ui, reasoning=config.reasoning)
        except MalformedOutput as exc:
            record["error_kind"] = "malformed"
            record["error"] = str(exc)
            continue
        tokens = (choice.get("logprobs") or {}).get("content")
        record.update(
            status="ok",
            labels=answers,
            logprobs_returned=bool(tokens),
            p_yes=label_probabilities(tokens, labels, ui) if tokens else None,
        )
        record.pop("error_kind", None)
        record.pop("error", None)
        break
    record["finished_at"] = datetime.now(UTC).isoformat()
    return record


# --- the per-run cache --------------------------------------------------------------------


class ItemCache:
    """Per-item results for one judge run, appended as they finish.

    `<directory>/run.json` names what the results were produced under - the merged config,
    the system prompt, the answer schema and the staged input, each by hash. A cache whose
    record differs is another run's and is refused rather than mixed in. `items.jsonl`
    holds one line per finished item, keyed by the item and by the hash of its own rendered
    message, so a changed item is asked again even inside an otherwise matching run.

    Only answered items are reused. A failed one is asked again on the next run: failures
    are few, and one caused by an outage should not need a flag to clear.
    """

    def __init__(self, directory: Path, run: dict, *, overwrite: bool = False):
        self.directory = directory
        self.items_path = directory / "items.jsonl"
        run_path = directory / "run.json"
        self._lock = threading.Lock()
        self._results: dict[str, dict] = {}
        if run_path.exists() and not overwrite:
            cached = json.loads(run_path.read_text(encoding="utf-8"))
            differing = sorted(k for k in run if cached.get(k) != run[k])
            if differing:
                raise SystemExit(
                    f"{jp.shown(directory)} holds results produced under a different "
                    f"{', '.join(differing)}.\n"
                    "  They are another run's and cannot be continued. Pass --overwrite "
                    "to discard them and start again."
                )
            if self.items_path.exists():
                for line in self.items_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        record = json.loads(line)
                        self._results[record["item"]] = record
        else:
            directory.mkdir(parents=True, exist_ok=True)
            self.items_path.unlink(missing_ok=True)
            run_path.write_text(
                json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

    def answered(self, item: str, message_sha256: str) -> dict | None:
        record = self._results.get(item)
        if (
            record
            and record["status"] == "ok"
            and record["message_sha256"] == message_sha256
        ):
            return record
        return None

    def add(self, item: str, message_sha256: str, record: dict) -> dict:
        record = {"item": item, "message_sha256": message_sha256, **record}
        with self._lock:
            self._results[item] = record
            with self.items_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def result(self, item: str) -> dict | None:
        return self._results.get(item)


# --- dry-run token estimate ---------------------------------------------------------------


def token_counter():
    """(count(text) -> int, description) for the dry run's approximate token totals.

    Approximate by construction: the judge's own tokeniser is not known here, so this is a
    general-purpose BPE vocabulary where tiktoken has one to hand, and a characters-per-token
    rule of thumb otherwise. Good for the order of magnitude of a bill, not for a context
    limit.
    """
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("o200k_base")
        return (
            lambda text: len(encoding.encode(text, disallowed_special=())),
            "tiktoken o200k_base",
        )
    except Exception:
        return lambda text: math.ceil(len(text) / 3.5), "characters / 3.5"
