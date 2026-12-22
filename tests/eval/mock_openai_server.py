#!/usr/bin/env python3
"""A small mock of an OpenAI-compatible chat-completions endpoint, for the judge checks.

Local only (127.0.0.1) and deterministic: every answer is derived from a hash of the item's
user message, so a re-run gives the same labels and a test can predict them. It stands in
for the endpoint's CONTRACT - structured output, token logprobs, failures - and says
nothing about how a real model or tokeniser behaves.

The requested model id selects the behaviour:

  mock-logprobs      answers with token logprobs (token boundaries varied per label)
  mock-no-logprobs   answers, `logprobs: null`
  mock-malformed     a third of items never parse, a third parse on the second ask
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
from typing import ClassVar

REASONING = (
    "Überlegung mit Umlauten: größtenteils gestützt. Ein Zitat im Text: "
    '"{label}": "Nein" - das ist nicht die Antwort.'
)


def _digest(*parts: str) -> int:
    return int(hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest(), 16)


def expected_answer(user: str, label: str) -> tuple[bool, float]:
    """(the mock's answer, its P(yes)) for one label of one item - shared with the checks."""
    value = _digest(user, label)
    answer = value % 2 == 0
    confidence = 0.55 + (value // 2 % 40) / 100  # 0.55 .. 0.94, on the chosen answer
    return answer, confidence if answer else 1 - confidence


def _entry(token: str, logprob: float = -0.01, alternatives=()) -> dict:
    def one(text: str, value: float) -> dict:
        return {"token": text, "logprob": value, "bytes": list(text.encode("utf-8"))}

    entry = one(token, logprob)
    entry["top_logprobs"] = [one(token, logprob), *(one(t, v) for t, v in alternatives)]
    return entry


def build_reply(
    user: str, schema: dict, *, with_logprobs: bool
) -> tuple[str, list | None]:
    """The reply content, built token by token so the logprobs spell exactly that content."""
    yes, no = next(
        spec["enum"] for spec in schema["properties"].values() if "enum" in spec
    )
    tokens = [_entry("{")]
    first = True
    for number, (name, spec) in enumerate(schema["properties"].items()):
        tokens.append(_entry(("" if first else ", ") + f'"{name}"'))
        first = False
        if "enum" not in spec:
            # The reasoning field: free text with multi-byte characters and a decoy that
            # quotes a label key, split mid-character to exercise byte offsets.
            text = json.dumps(
                REASONING.format(label=next(reversed(schema["properties"]))),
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
        answer, p_yes = expected_answer(user, name)
        chosen, other = (yes, no) if answer else (no, yes)
        p_chosen = p_yes if answer else 1 - p_yes
        # Split the chosen answer's mass over two spellings, and add an unrelated token, so
        # the extractor has to sum by answer rather than read one alternative.
        logs = (
            math.log(p_chosen * 0.9),
            math.log(p_chosen * 0.1),
            math.log(1 - p_chosen),
        )
        noise = ("vielleicht", math.log(0.02))
        style = number % 3
        if style == 0:  # the answer is its own token
            tokens.append(_entry(': "'))
            tokens.append(
                _entry(
                    chosen,
                    logs[0],
                    [(chosen.lower(), logs[1]), (other, logs[2]), noise],
                )
            )
            tokens.append(_entry('"'))
        elif style == 1:  # the opening quote rides on the answer token
            tokens.append(_entry(":"))
            tokens.append(
                _entry(
                    f' "{chosen}',
                    logs[0],
                    [(f' "{chosen.lower()}', logs[1]), (f' "{other}', logs[2]), noise],
                )
            )
            tokens.append(_entry('"'))
        else:  # the answer is split into two tokens
            tokens.append(_entry(': "'))
            tokens.append(
                _entry(
                    chosen[0],
                    logs[0],
                    [(chosen[0].lower(), logs[1]), (other[:2], logs[2]), noise],
                )
            )
            tokens.append(_entry(chosen[1:] + '"'))
    tokens.append(_entry("}"))
    content = b"".join(bytes(t["bytes"]) for t in tokens).decode("utf-8")
    return content, tokens if with_logprobs else None


class Handler(BaseHTTPRequestHandler):
    # Per (model, user message): how often it was asked. Plus a total under "requests".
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
        user = request["messages"][-1]["content"]
        schema = request["response_format"]["json_schema"]["schema"]
        with self.lock:
            self.calls[(model, user)] += 1
            asked = self.calls[(model, user)]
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
            user,
            schema,
            with_logprobs=model != "mock-no-logprobs" and bool(request.get("logprobs")),
        )
        if model == "mock-malformed":
            bucket = _digest(user) % 3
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
