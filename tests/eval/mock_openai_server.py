#!/usr/bin/env python3
"""A small mock of an OpenAI-compatible chat-completions endpoint, for the judge checks.

Local only (127.0.0.1) and deterministic: every answer is derived from a hash of the whole
prompt - system message, user message and the answer field - so a re-run gives the same
labels, a test can predict them, and a client that sent the wrong prompt, or read the wrong
field, gets answers the test does not expect. It stands in for the endpoint's CONTRACT -
structured output, token logprobs, failures - and says nothing about how a real model
behaves.

The token layouts and probability cases are chosen to make a wrong extractor fail (CASES,
STYLES below). The first two layouts are the ones two live vLLM runs showed, where "Ja" is
one token, "Nein" starts as `Ne` or `N`, and `J` is offered as an alternative beside `Ja`.

The requested model id selects the behaviour:

  mock-logprobs      answers with token logprobs (layout and case varied per answer)
  mock-no-logprobs   answers, `logprobs: null`
  mock-malformed     a sixth of requests never parse, a third parse on the second ask
  mock-flaky         every item fails once (429 or 500) before it is answered
  mock-down          every request fails with 503
  mock-forbidden     every request fails with 401

Run it by hand to try the judge end to end without a model:

  tests/eval/mock_openai_server.py --port 8765
  JUDGE_MOCK_BASE_URL=http://127.0.0.1:8765/v1 scripts/eval/judge_evaluators.py ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import ClassVar

REASONING = (
    "Überlegung mit Umlauten: größtenteils gestützt. Ein Zitat im Text: "
    '"{field}": "Nein" - das ist nicht die Antwort.'
)

# What the alternatives at an answer's token look like, by hash. Each is a way for a wrong
# extractor to go wrong; `expected_answer` says what a right one reads.
#
#   split         the usual case, as on the live runs: yes-mass on `Ja` and `J`, no-mass
#                 on `Ne` and `N` - four mutually exclusive next tokens, two per answer, so
#                 an answer's mass is the sum of its two - and a little on tokens that are
#                 neither answer (`Jahr`, `ja`, ` Ja`). Reading one alternative per answer,
#                 or matching answers loosely, gives a different number.
#   below_half    "Ja" is generated with 0.45 while "Nein" holds 0.55 over two tokens:
#                 P(yes) is 0.45 beside a yes - right, and a real disagreement.
#   tie           both answers at exactly 0.5; either may be the one generated.
#   no_alternatives   `top_logprobs` empty: one-sided, so no probability.
#   other_outside     only the generated answer's side among the alternatives: likewise.
CASES = (
    "split",
    "split",
    "split",
    "split",
    "below_half",
    "tie",
    "no_alternatives",
    "other_outside",
)
# How the answer is laid out in tokens:
#   live      `{` `\n` ` ` ` "` key `":` ` "` ANSWER `"` - the first live run
#   pieces    `{` `\n` `  ` `"` key in several tokens `":` ` "` ANSWER `"` - the second
#             live run, another model: the key is not one token
#   merged    the opening quote rides on the answer token, and the other answer's
#             alternative carries different whitespace before its quote
#   compact   no whitespace at all
STYLES = ("live", "pieces", "merged", "compact")
NOISE_SHARE = 0.04


def _digest(*parts: str) -> int:
    return int(hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest(), 16)


def expected_answer(system: str, user: str, field: str) -> SimpleNamespace:
    """What the mock answers for one field of one request, and what a right client reads.

    `answer` is the answer generated, `p_yes` the P(yes) its alternatives spell (None where
    they are one-sided), `case` and `style` which of CASES and STYLES applies.
    """
    value = _digest(system, user, field)
    answer = value % 2 == 0
    case = CASES[value // 2 % len(CASES)]
    style = STYLES[value // 16 % len(STYLES)]
    # 0.55 .. 0.94, on the generated answer
    confidence = 0.55 + (value // 64 % 40) / 100
    p_yes: float | None = confidence if answer else 1 - confidence
    if case == "below_half":
        answer, p_yes = True, 0.45
    elif case == "tie":
        p_yes = 0.5
    elif case in ("no_alternatives", "other_outside"):
        p_yes = None
    return SimpleNamespace(answer=answer, p_yes=p_yes, case=case, style=style)


def malformed_bucket(user: str) -> int:
    """For mock-malformed: 0 never parses, 1 parses on the second ask, 2 always parses.

    By request - a sixth never, a third on the second ask: the user message, which in a
    one-label request ends with its question, so the requests of one item do not all share
    a fate and an item of five labels still has a fair chance of being answered.
    """
    return (0, 1, 1, 2, 2, 2)[_digest(user) % 6]


def _one(text: str, logprob: float) -> dict:
    return {"token": text, "logprob": logprob, "bytes": list(text.encode("utf-8"))}


def _entry(token: str, logprob: float = -0.01, alternatives=None) -> dict:
    """A generated token. `alternatives` None means the token alone was returned."""
    entry = _one(token, logprob)
    entry["top_logprobs"] = (
        [_one(token, logprob)]
        if alternatives is None
        else [_one(text, value) for text, value in alternatives]
    )
    return entry


def _answer_tokens(expected: SimpleNamespace, yes: str, no: str) -> list[dict]:
    """The tokens spelling one answer, the first carrying the alternatives of its case.

    "Ja" is one token; "Nein" is `Ne` + `in`. Token probabilities are (answer, token):
    the generated token is always the single likeliest, as under greedy decoding.
    """
    lead = ' "' if expected.style == "merged" else ""
    # The other answer's alternative under the merged layout: same value, no space.
    other_lead = '"' if expected.style == "merged" else ""
    yes_lead, no_lead = (lead, other_lead) if expected.answer else (other_lead, lead)
    if expected.case == "below_half":
        shares = {"yes": [(yes, 0.45)], "no": [(no[:2], 0.40), (no[:1], 0.15)]}
        noise = []
    elif expected.case == "tie":
        shares = {"yes": [(yes, 0.5)], "no": [(no[:2], 0.5)]}
        noise = []
    else:
        rest = 1 - NOISE_SHARE
        p_yes = expected.p_yes
        if p_yes is None:  # one-sided: the generated answer's own tokens only
            p_yes = 0.9 if expected.answer else 0.1
        shares = {
            "yes": [(yes, p_yes * rest * 0.97), (yes[:1], p_yes * rest * 0.03)],
            "no": [
                (no[:2], (1 - p_yes) * rest * 0.8),
                (no[:1], (1 - p_yes) * rest * 0.2),
            ],
        }
        # Neither answer: a longer word, another case, and a space inside the string.
        noise = [
            (lead + yes + "hr", NOISE_SHARE / 2),
            (lead + yes.lower(), NOISE_SHARE / 4),
            (lead + " " + yes, NOISE_SHARE / 4),
        ]
    alternatives = [
        *((yes_lead + text, share) for text, share in shares["yes"]),
        *((no_lead + text, share) for text, share in shares["no"]),
    ]
    generated = lead + (yes if expected.answer else no[:2])
    assert dict(alternatives)[generated] == max(share for _, share in alternatives)
    if expected.case == "other_outside":
        own = yes_lead if expected.answer else no_lead
        side = shares["yes" if expected.answer else "no"]
        alternatives = [(own + text, share) for text, share in side]
    alternatives = [(text, math.log(share)) for text, share in (*alternatives, *noise)]
    first = _entry(
        generated,
        dict(alternatives)[generated],
        None if expected.case == "no_alternatives" else alternatives,
    )
    return [first] if expected.answer else [first, _entry(no[2:])]


def build_reply(
    system: str, user: str, schema: dict, *, with_logprobs: bool
) -> tuple[str, list | None]:
    """The reply content, built token by token so the logprobs spell exactly that content."""
    yes, no = next(
        spec["enum"] for spec in schema["properties"].values() if "enum" in spec
    )
    tokens = [_entry("{")]
    for position, (name, spec) in enumerate(schema["properties"].items()):
        if position:
            tokens.append(_entry(","))
        if "enum" not in spec:
            # The reasoning field: free text with multi-byte characters and a decoy that
            # quotes an answer field, split mid-character to exercise byte offsets.
            tokens.append(_entry(f' "{name}"'))
            text = json.dumps(
                REASONING.format(field=next(reversed(schema["properties"]))),
                ensure_ascii=False,
            )
            raw = (": " + text).encode("utf-8")
            cut = raw.index("Ü".encode()) + 1
            for part in (raw[:cut], raw[cut:]):
                tokens.append(
                    {
                        "token": part.decode("utf-8", errors="replace"),
                        "logprob": -0.01,
                        "bytes": list(part),
                        "top_logprobs": [],
                    }
                )
            continue
        expected = expected_answer(system, user, name)
        if expected.style == "live":
            tokens += [_entry("\n"), _entry(" "), _entry(' "'), _entry(name)]
            tokens += [_entry('":'), _entry(' "')]
        elif expected.style == "pieces":
            tokens += [_entry("\n"), _entry("  "), _entry('"')]
            tokens += [_entry(name[i : i + 5]) for i in range(0, len(name), 5)]
            tokens += [_entry('":'), _entry(' "')]
        elif expected.style == "merged":
            tokens += [_entry(f' "{name}"'), _entry(":")]
        else:
            tokens += [_entry(f'"{name}'), _entry('":"')]
        tokens += _answer_tokens(expected, yes, no)
        tokens.append(_entry('"'))
    tokens += [_entry("\n"), _entry("}")]
    content = b"".join(bytes(t["bytes"]) for t in tokens).decode("utf-8")
    return content, tokens if with_logprobs else None


class Handler(BaseHTTPRequestHandler):
    # Per (model, system, user message): how often it was asked. Plus a total under
    # "requests".
    calls: ClassVar[Counter] = Counter()
    lock = threading.Lock()

    def log_message(self, *args) -> None:  # quiet
        pass

    def _send(self, status: int, body: dict, headers: dict | None = None) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self.path.endswith("/chat/completions"):
            return self._send(404, {"error": "unknown path"})
        model = request["model"]
        system = request["messages"][0]["content"]
        user = request["messages"][-1]["content"]
        schema = request["response_format"]["json_schema"]["schema"]
        with self.lock:
            self.calls[(model, system, user)] += 1
            asked = self.calls[(model, system, user)]
            self.calls["requests"] += 1

        if model == "mock-forbidden":
            return self._send(401, {"error": "invalid api key"})
        if model == "mock-down":
            return self._send(503, {"error": "overloaded"})
        if model == "mock-flaky" and asked == 1:
            if _digest(user) % 2:
                return self._send(429, {"error": "rate limited"}, {"Retry-After": "0"})
            return self._send(500, {"error": "internal error"})

        content, logprobs = build_reply(
            system,
            user,
            schema,
            with_logprobs=model != "mock-no-logprobs" and bool(request.get("logprobs")),
        )
        if model == "mock-malformed":
            bucket = malformed_bucket(user)
            if bucket == 0 or (bucket == 1 and asked == 1):
                content, logprobs = (
                    "Die Antwort lautet: " + content[: len(content) // 2],
                    None,
                )
        self._send(
            200,
            {
                "id": "mock",
                "object": "chat.completion",
                "model": f"{model}-served",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": content},
                        "logprobs": {"content": logprobs} if logprobs else None,
                    }
                ],
                "usage": {
                    "prompt_tokens": len(json.dumps(request["messages"])) // 4,
                    "completion_tokens": len(content) // 4,
                },
            },
        )


def start(port: int = 0) -> ThreadingHTTPServer:
    """Serve on 127.0.0.1 in a daemon thread; the bound port is `server.server_port`."""
    Handler.calls = Counter()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"mock endpoint on http://127.0.0.1:{server.server_port}/v1")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
