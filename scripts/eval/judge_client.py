"""The LLM judge's endpoint side: one request, its answer, its scores, and the run's cache.

Talks to any OpenAI-compatible chat-completions endpoint over plain HTTP. What it is strict
about, because each is a way for a judge's numbers to be quietly wrong:

- **An answer is parsed or it is a failure.** The reply must be the JSON object the schema
  asked for, every label answered with one of the two UI options. Anything else is asked
  again and then recorded as a failure - never repaired, guessed or dropped.
- **A score is a token probability or it is absent.** P(yes) is read from the logprobs at
  the token where each answer starts: p(yes) / (p(yes) + p(no)) over the alternatives the
  endpoint returned there. Where the endpoint returns no logprobs, or only one of the two
  answers has any mass among the alternatives, there is no score - never a hard 1.0 or 0.0,
  and never a confidence the model reports about itself.
- **The evidence is kept, not only the result.** The alternatives each P(yes) was computed
  from are cached with the answer, so a score can be audited, and recomputed under a
  changed rule, without asking the model again.
- **Nothing is paid for twice.** Every finished request is appended to a per-run cache as
  it completes, so an interrupted run continues and a re-run only asks for what is missing.

The token-position logic is exercised against a mock server (tests/eval/). The mock's first
two token layouts are the ones two live vLLM runs showed - `{`, newline, whitespace, a
quote, the key as one token or several, `":`, ` "`, then `Ja` as one token or `Ne` + `in`,
with `Ja`, `J`, `Ne` and `N` among the alternatives - but another tokeniser or server may
differ, and the run's counts are how that would show: see docs/synthetic-evaluators.md.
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

# What a run's cached evidence was located and recorded by. Part of what a cache is keyed
# on: evidence found by another version of answer_evidence is not continued. The rule that
# turns evidence into P(yes) is NOT part of it - that is recomputed on every read.
EXTRACTOR_VERSION = 2
# |P(yes) - 0.5| at or below this is a tie: half-precision logits tie exactly often enough
# to matter (about 0.8% of labels on the first live run), greedy decoding then picks either
# answer, and neither choice contradicts the probability.
TIE_MARGIN = 1e-3
JSON_WHITESPACE = b" \t\n\r"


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


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    """json.loads keeps the last of two equal keys and says nothing; this refuses instead.

    `{"helpful": "Nein", "helpful": "Ja"}` is two answers to one question, and picking one
    would be guessing.
    """
    keys = [key for key, _ in pairs]
    repeated = sorted({key for key in keys if keys.count(key) > 1})
    if repeated:
        raise MalformedOutput(f"field(s) given more than once: {', '.join(repeated)}")
    return dict(pairs)


def parse_answer(
    content: str | None,
    labels: tuple[str, ...],
    ui: SimpleNamespace,
    *,
    reasoning: bool,
) -> dict[str, int]:
    """The labels in a reply, as 0/1 - or MalformedOutput. Nothing is inferred.

    The reply must be exactly the object the schema describes: the labels asked for (after
    the reasoning field, where that variant is on), each once and each answered with one of
    the two UI options. Case and surrounding whitespace are the only tolerance - a model
    that answers "ja" under a schema that says "Ja" has still answered, while one that
    wraps the object in prose, omits a label or invents a third option has not.
    """
    try:
        answer = json.loads(content or "", object_pairs_hook=_no_duplicate_keys)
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


def answer_evidence(
    tokens: list[dict], labels: tuple[str, ...]
) -> dict[str, dict | None]:
    """Per label: the alternatives at the token where its answer starts, or None.

    The answer-token position is the token holding the first character of the label's value
    - found in the text the tokens themselves spell, not by assuming how a tokeniser splits
    `"helpful": "Ja"` (the key alone may be several tokens). The LAST occurrence of each
    label's key is used: in the reasoning variant the free-text field comes first and could
    quote a key, while the real one always follows it.

    What is returned is what gets cached, and everything read_probability needs:

    - `lead_in`: the bytes of the chosen token that precede the answer (an opening quote
      riding on the answer token, say), hex-encoded; empty when the answer starts the token.
    - `alternatives`: every alternative the endpoint returned at that position as
      {token, bytes (hex), logprob}, with `chosen: true` on the one that was generated. The
      chosen token is added if the endpoint's alternatives leave it out.

    None means the position could not be located. Nothing is classified or summed here, so
    a change to how alternatives are read never needs the model asked again.
    """
    pieces = [_token_bytes(entry) for entry in tokens]
    text = b"".join(pieces)
    starts = []
    offset = 0
    for piece in pieces:
        starts.append(offset)
        offset += len(piece)

    result: dict[str, dict | None] = {}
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
        entry = tokens[index]
        alternatives = [
            {
                "token": alternative.get("token", ""),
                "bytes": _token_bytes(alternative).hex(),
                "logprob": alternative.get("logprob"),
                "chosen": _token_bytes(alternative) == pieces[index],
            }
            for alternative in entry.get("top_logprobs") or []
        ]
        if not any(alternative["chosen"] for alternative in alternatives):
            alternatives.append(
                {
                    "token": entry.get("token", ""),
                    "bytes": pieces[index].hex(),
                    "logprob": entry.get("logprob"),
                    "chosen": True,
                }
            )
        result[label] = {
            "lead_in": pieces[index][: value_start - starts[index]].hex(),
            "alternatives": alternatives,
        }
    return result


def _after_lead_in(piece: bytes, lead_in: bytes) -> bytes | None:
    """What an alternative token holds after the chosen token's lead-in, or None.

    With no lead-in the answer starts the token and the alternative is taken whole. A
    lead-in is JSON between the colon and the answer, ending in the opening quote, where
    whitespace is insignificant: ` "Ja` and `"Nein` open the same value, so the lead-in is
    matched ignoring whitespace. What follows the quote is inside the string and is exact.
    """
    wanted = bytes(b for b in lead_in if b not in JSON_WHITESPACE)
    matched = 0
    for position, byte in enumerate(piece):
        if matched == len(wanted):
            return piece[position:]
        if byte in JSON_WHITESPACE:
            continue
        if byte != wanted[matched]:
            return None
        matched += 1
    return b"" if matched == len(wanted) else None


def _class_of(remainder: bytes, yes: str, no: str) -> str | None:
    """Which answer a token can only be the start of: "yes", "no", or None.

    Exact, as the schema's enum is: the token must be a prefix of `Ja"` or `Nein"`, or
    carry one of them whole and run on. So `J`, `Ja` and `Ja",` count for yes and `N`, `Ne`,
    `Nein"` for no, while `Jahr`, `ja`, ` Ja` and `Nicht` count for neither - under
    structured output none of them can become a valid answer.
    """
    text = remainder.decode("utf-8", errors="replace")
    if not text:
        return None
    fits = [
        name
        for name, word in (("yes", yes), ("no", no))
        if (word + '"').startswith(text) or text.startswith(word + '"')
    ]
    return fits[0] if len(fits) == 1 else None


def read_probability(
    evidence: dict | None, answer: int, ui: SimpleNamespace
) -> tuple[float | None, str | None]:
    """(P(yes), None) from one label's cached evidence - or (None, why not).

    Every alternative that can only begin one of the two answers, after the same lead-in
    the chosen token has, adds its probability to that answer's mass, and
    P(yes) = p(yes) / (p(yes) + p(no)). The alternatives are mutually exclusive next
    tokens, so nothing is counted twice: where `Ja` and `J` are both offered they are two
    different ways to begin "Ja" and both belong to yes, as `Ne` and `N` both belong to no.
    The value is reported as it comes out: 0.5 stays
    0.5, and a P(yes) below 0.5 beside a "Ja" is possible and not an error, because greedy
    decoding picks the likeliest single token and "Nein" may be spread over two (`Ne`, `N`).

    There is no probability, and the reason is returned instead, when

    - `position_not_found`: the answer's token could not be located in the logprobs;
    - `answer_token_mismatch`: the token at that position does not spell the answer that
      was given - the position is wrong, so nothing read there is trusted;
    - `one_sided`: only one answer has any mass among the alternatives - none were
      returned, the other answer fell outside the top-k, or it was spelled with a different
      lead-in. The true value is then somewhere short of 1.0 or 0.0, and reporting the
      endpoint would be inventing a certainty.
    """
    if evidence is None:
        return None, "position_not_found"
    lead_in = bytes.fromhex(evidence["lead_in"])
    mass = {"yes": 0.0, "no": 0.0}
    chosen = None
    for alternative in evidence["alternatives"]:
        remainder = _after_lead_in(bytes.fromhex(alternative["bytes"]), lead_in)
        side = None if remainder is None else _class_of(remainder, ui.yes, ui.no)
        if alternative["chosen"]:
            chosen = side
        if side is not None and alternative["logprob"] is not None:
            mass[side] += math.exp(alternative["logprob"])
    if chosen != ("yes" if answer else "no"):
        return None, "answer_token_mismatch"
    if not mass["yes"] or not mass["no"]:
        return None, "one_sided"
    return mass["yes"] / (mass["yes"] + mass["no"]), None


def with_probabilities(record: dict, ui: SimpleNamespace) -> dict:
    """An answered record with `p_yes` (and why any is missing) derived from its evidence.

    Applied when a reply arrives and again whenever a cached record is read, so what a run
    files always follows the current reading rule, whatever was cached beside the evidence.
    """
    if record.get("status") != "ok" or not record.get("logprobs_returned"):
        return record
    read = {
        label: read_probability(record["evidence"].get(label), answer, ui)
        for label, answer in record["labels"].items()
    }
    return {
        **record,
        "p_yes": {label: p_yes for label, (p_yes, _) in read.items()},
        "p_yes_missing": {label: why for label, (_, why) in read.items() if why},
    }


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
            evidence=answer_evidence(tokens, labels) if tokens else None,
            p_yes=None,
        )
        record.pop("error_kind", None)
        record.pop("error", None)
        record = with_probabilities(record, ui)
        break
    record["finished_at"] = datetime.now(UTC).isoformat()
    return record


# --- the per-run cache --------------------------------------------------------------------


class ItemCache:
    """Per-request results for one judge run, appended as they finish.

    `<directory>/run.json` names what the results were produced under - the merged config,
    the endpoint, the system prompt, the answer schema, the staged input and the extractor
    version. A cache whose record differs in any of them is another run's and is refused
    rather than mixed in: the same config pointed at a different server is a different run.

    `items.jsonl` holds one line per finished request, keyed by the item, by what was asked
    of it (`ask`: one label, or `all` of them at once in the joint variant) and by the
    hash of the request's own user message, so a changed item is asked again
    even inside an otherwise matching run. An answered line carries the answer, the
    evidence its probabilities are read from (answer_evidence) and, for reading by eye, the
    P(yes) derived from it at the time - which is recomputed on every read.

    Only answered requests are reused. A failed one is asked again on the next run:
    failures are few, and one caused by an outage should not need a flag to clear. A line
    that does not parse - the process was killed mid-append - is dropped with a warning,
    and its request asked again.
    """

    def __init__(self, directory: Path, run: dict, *, overwrite: bool = False):
        self.directory = directory
        self.items_path = directory / "items.jsonl"
        run_path = directory / "run.json"
        self._lock = threading.Lock()
        self._results: dict[tuple[str, str], dict] = {}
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
                self._load()
        else:
            directory.mkdir(parents=True, exist_ok=True)
            self.items_path.unlink(missing_ok=True)
            run_path.write_text(
                json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

    def _load(self) -> None:
        kept = []
        lines = self.items_path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                key = (record["item"], record["ask"])
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
            kept.append(line)
            self._results[key] = record
        dropped = sum(1 for line in lines if line.strip()) - len(kept)
        if dropped:
            # Rewritten without them: a partial last line has no newline, and the next
            # append would otherwise be glued onto it and lost with it.
            print(
                f"warning: {jp.shown(self.items_path)} held {dropped} line(s) that do "
                "not parse (an interrupted write); dropped, and asked again.",
                file=sys.stderr,
            )
            replacement = self.items_path.with_suffix(".jsonl.rewriting")
            replacement.write_text("".join(f"{line}\n" for line in kept), "utf-8")
            replacement.replace(self.items_path)

    def answered(self, item: str, ask: str, message_sha256: str) -> dict | None:
        record = self._results.get((item, ask))
        if (
            record
            and record["status"] == "ok"
            and record["message_sha256"] == message_sha256
        ):
            return record
        return None

    def add(self, item: str, ask: str, message_sha256: str, record: dict) -> dict:
        record = {
            "item": item,
            "ask": ask,
            "message_sha256": message_sha256,
            **record,
        }
        with self._lock:
            self._results[(item, ask)] = record
            with self.items_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def result(self, item: str, ask: str) -> dict | None:
        return self._results.get((item, ask))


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
