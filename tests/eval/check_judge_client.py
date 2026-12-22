#!/usr/bin/env python3
"""Checks on the LLM judge's endpoint side, against the local mock. Plain asserts, no pytest:

    .venv/bin/python tests/eval/check_judge_client.py

Covers answer parsing, P(yes) from token logprobs (and the cases where there is none), retry
and failure handling, the per-run cache (resume, no second payment, the evidence it keeps,
refusal of another run's results) and the dry run.
Nothing leaves this machine: the only endpoint is tests/eval/mock_openai_server.py on
127.0.0.1, and every item is made up.

What this does NOT establish: how a real tokeniser splits the answer, or what a real
endpoint returns as alternatives under structured output. The mock varies token boundaries
on purpose, but it is a stand-in for the contract, not for a model.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import httpx
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

import check_judge_prompt as prompt_checks
import eval_common as ec
import judge_client as jc
import judge_evaluators as je
import judge_prompt as jp
import mock_openai_server as mock
import predict_evaluators as pe

BASE_URL_ENV = "JUDGE_MOCK_BASE_URL"


def refused(call, needle: str) -> None:
    try:
        call()
    except SystemExit as exc:
        assert needle in str(exc), exc
    else:
        raise AssertionError(f"expected a refusal mentioning {needle!r}")


def mock_judge(directory: Path, model: str, **overrides) -> str:
    """A judge config file pointing at the mock; returns its path for --judge."""
    path = directory / f"{model}.yaml"
    values = {
        "model": model,
        "serving": "local mock",
        "base_url_env": BASE_URL_ENV,
        "api_key_env": "JUDGE_MOCK_API_KEY",
        "concurrency": 4,
        "max_attempts": 3,
        **overrides,
    }
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return str(path)


def staged_fixture(task: str) -> pd.DataFrame:
    """A made-up staged population for one task, in the columns predict-inputs writes."""
    rows = []
    for q in range(6):
        domain = ("gesundheit", "europas-zukunft")[q % 2]
        query = f"Erfundene Anfrage {q}: Was sagt die Studie {q}?"
        answer = f"Erfundene Antwort {q} mit Verweis [1]."
        if task == "retrieval":
            for rank in (1, 2, 3):
                rows.append(
                    {
                        "query": query,
                        "chunk": f"Erfundener Textabschnitt {q}.{rank} über Äpfel.",
                        "record_uuid": f"uuid-{q}",
                        "chunk_id": f"doc{q}{rank}-c1",
                        "chunk_rank": rank,
                        "n_retrieved_chunks": 3,
                        "source_domain": domain,
                    }
                )
        elif task == "grounding":
            rows.append(
                {
                    "answer": answer,
                    "context_set": f"[1] Erfundener Kontext {q}.",
                    "record_uuid": f"uuid-{q}",
                    "source_domain": domain,
                }
            )
        else:
            rows.append(
                {
                    "query": query,
                    "answer": answer,
                    "record_uuid": f"uuid-{q}",
                    "source_domain": domain,
                }
            )
    return pd.DataFrame(rows)


def stage(task: str, population: str = "annotated") -> None:
    """Write a fixture where the judge looks for it, with the sidecar the guard checks."""
    pe.write_staged(
        pe.PREDICT_INPUTS / population / f"{task}.csv",
        staged_fixture(task),
        {"task": task, "population": population, "freeze_date": ec.FREEZE_DATE},
    )


def check_parsing(ui) -> None:
    labels = ec.LABELS["retrieval"]
    good = '{"topically_relevant": "Ja", "evidence_sufficient": "Nein", "misleading": "nein "}'
    assert jc.parse_answer(good, labels, ui, reasoning=False) == {
        "topically_relevant": 1,
        "evidence_sufficient": 0,
        "misleading": 0,
    }
    with_reasoning = good.replace("{", '{"begruendung": "kurz", ', 1)
    assert (
        jc.parse_answer(with_reasoning, labels, ui, reasoning=True)["misleading"] == 0
    )
    # A one-label request is answered by an object with that one field.
    one = '{"misleading": "Ja"}'
    assert jc.parse_answer(one, ("misleading",), ui, reasoning=False) == {
        "misleading": 1
    }
    for bad, asked, why in (
        (None, labels, "no content"),
        ("", labels, "empty"),
        ("Antwort: " + good, labels, "prose around the object"),
        ("```json\n" + good + "\n```", labels, "a code fence"),
        ('["Ja", "Nein", "Nein"]', labels, "not an object"),
        (good.replace(', "misleading": "nein "', ""), labels, "a field missing"),
        (good.replace("}", ', "extra": "Ja"}'), labels, "a field nobody asked for"),
        (good.replace('"Ja"', '"Vielleicht"'), labels, "a third option"),
        (good.replace('"Ja"', "true"), labels, "a boolean instead of the option"),
        (with_reasoning, labels, "reasoning when none was asked for"),
        # Two answers to one question: json.loads alone would keep the last and say nothing.
        (
            good.replace("{", '{"topically_relevant": "Nein", ', 1),
            labels,
            "a field given twice",
        ),
        (
            good.replace("}", ', "misleading": "nein "}'),
            labels,
            "a field repeated identically",
        ),
        ('{"misleading": "Ja", "misleading": "Nein"}', ("misleading",), "one twice"),
        # One label asked: the answer to another, or to all of them, is not an answer.
        ('{"topically_relevant": "Ja"}', ("misleading",), "another label's answer"),
        (good, ("misleading",), "every label where one was asked"),
        (one, labels, "one label where every one was asked"),
    ):
        try:
            jc.parse_answer(bad, asked, ui, reasoning=False)
        except jc.MalformedOutput:
            continue
        raise AssertionError(f"parsed a reply with {why}")
    print("ok  parsing: the schema's object or a failure, duplicate fields refused")


def check_probabilities(ui) -> None:
    """The extractor on constructed token sequences - each a way to read P(yes) wrongly."""
    log = math.log

    def one(text, value, with_bytes=True):
        item = {"token": text, "logprob": value}
        if with_bytes:
            item["bytes"] = list(text.encode("utf-8"))
        return item

    def entry(token, logprob=-0.01, alternatives=None, with_bytes=True):
        """A generated token; `alternatives` None means none were returned."""
        return {
            **one(token, logprob, with_bytes),
            "top_logprobs": [one(t, v, with_bytes) for t, v in alternatives or ()],
        }

    def live(*answer_tokens):
        """The layout the live run showed: { \\n ' ' ' "' field '":' ' "' ANSWER '"'."""
        head = [entry(t) for t in ("{", "\n", " ", ' "', "a", '":', ' "')]
        return [*head, *answer_tokens, entry('"'), entry("\n"), entry("}")]

    def pieces(*answer_tokens, key=("top", "ically", "_relevant")):
        """The second live layout: { \\n '  ' '"' the key in pieces '":' ' "' ANSWER '"'."""
        head = [entry(t) for t in ("{", "\n", "  ", '"', *key, '":', ' "')]
        return [*head, *answer_tokens, entry('"'), entry("\n"), entry("}")]

    def read(tokens, answer, field="a"):
        evidence = jc.answer_evidence(tokens, (field,))[field]
        # What is cached is what is read: the evidence must survive JSON unchanged.
        assert json.loads(json.dumps(evidence)) == evidence
        return jc.read_probability(evidence, answer, ui)

    def close(got, expected):
        return got[1] is None and math.isclose(got[0], expected, abs_tol=1e-12)

    # The alternatives both live runs showed: `Ja`, `Ne`, `N`, `J`. They are four different
    # next tokens, so each counts once, for the answer it begins: `J` beside `Ja` adds to
    # yes (0.6 + 0.02), `N` beside `Ne` to no (0.3 + 0.08). Reading only the largest of
    # each gives 0.667, crediting `J` to no gives 0.6, dropping the bare letters 0.667.
    alternatives = [
        ("Ja", log(0.6)),
        ("Ne", log(0.3)),
        ("N", log(0.08)),
        ("J", log(0.02)),
    ]
    assert close(read(live(entry("Ja", log(0.6), alternatives)), 1), 0.62)
    assert close(read(live(entry("Ne", log(0.3), alternatives), entry("in")), 0), 0.62)
    # The same under the second live layout, where the key is several tokens.
    assert close(
        read(
            pieces(entry("Ja", log(0.6), alternatives)), 1, field="topically_relevant"
        ),
        0.62,
    )
    evidence = jc.answer_evidence(
        pieces(entry("Ja", log(0.6), alternatives)), ("topically_relevant",)
    )["topically_relevant"]
    assert [a["token"] for a in evidence["alternatives"]] == ["Ja", "Ne", "N", "J"]
    assert [a["chosen"] for a in evidence["alternatives"]] == [
        True,
        False,
        False,
        False,
    ]
    # A bare `J` generated, then `a`: still the start of "Ja", and read the same way.
    assert close(
        read(
            live(entry("J", log(0.6), [("J", log(0.6)), ("N", log(0.4))]), entry("a")),
            1,
        ),
        0.6,
    )

    # Greedy picks the likeliest TOKEN: "Ja" at 0.45 is generated although "Nein" holds
    # 0.55 over two tokens. P(yes) is reported as it is - below 0.5, beside a yes.
    alternatives = [("Ja", log(0.45)), ("Ne", log(0.40)), ("N", log(0.15))]
    assert close(read(live(entry("Ja", log(0.45), alternatives)), 1), 0.45)

    # An exact tie stays exactly 0.5, whichever answer was generated.
    alternatives = [("Ja", log(0.5)), ("Ne", log(0.5))]
    assert read(live(entry("Ne", log(0.5), alternatives), entry("in")), 0) == (
        0.5,
        None,
    )
    assert read(live(entry("Ja", log(0.5), alternatives)), 1) == (0.5, None)

    # One-sided: no alternatives, or the other answer outside the top-k. Never 1.0 or 0.0.
    assert read(live(entry("Ja", log(0.55))), 1) == (None, "one_sided")
    assert read(live({**one("Ja", log(0.55)), "top_logprobs": None}), 1) == (
        None,
        "one_sided",
    )
    alternatives = [
        ("Ja", log(0.6)),
        ("ja", log(0.1)),
        ("Yes", log(0.1)),
        ("Das", log(0.1)),
    ]
    assert read(live(entry("Ja", log(0.6), alternatives)), 1) == (None, "one_sided")
    alternatives = [("Ne", log(0.6)), ("N", log(0.3)), ("Nicht", log(0.1))]
    assert read(live(entry("Ne", log(0.6), alternatives), entry("in")), 0) == (
        None,
        "one_sided",
    )

    # What counts as the start of an answer is exact: a prefix of `Ja"` or `Nein"`.
    for token, side in {
        "J": "yes",
        "Ja": "yes",
        'Ja"': "yes",
        'Ja",': "yes",
        "N": "no",
        "Ne": "no",
        "Nei": "no",
        "Nein": "no",
        'Nein"}': "no",
        "Jahr": None,
        "Januar": None,
        "Jein": None,
        "ja": None,
        " Ja": None,
        "Yes": None,
        "Nicht": None,
        "No": None,
        "Neu": None,
        "n": None,
        "": None,
    }.items():
        assert jc._class_of(token.encode(), ui.yes, ui.no) == side, token
    alternatives = [
        ("Ja", log(0.5)),
        ("Ne", log(0.25)),
        ("Jahr", log(0.2)),
        ("ja", log(0.05)),
    ]
    assert close(read(live(entry("Ja", log(0.5), alternatives)), 1), 0.5 / 0.75)

    # The opening quote rides on the answer token, and the other answer's alternative
    # carries different whitespace before its quote: the same value, so its mass counts.
    for lead, other_lead in ((' "', '"'), ('"', ' "'), (': "', ':"'), (' "', ' "')):
        tokens = [
            entry('{"a"'),
            *([] if lead.startswith(":") else [entry(":")]),
            entry(
                f"{lead}Ja",
                log(0.5),
                [(f"{lead}Ja", log(0.5)), (f"{other_lead}Nein", log(0.45))],
            ),
            entry('"}'),
        ]
        assert close(read(tokens, 1), 0.5 / 0.95), (lead, other_lead)
    # ... but whitespace INSIDE the string is not the same value.
    tokens = [
        entry('{"a":"'),
        entry("Ja", log(0.5), [("Ja", log(0.5)), (" Nein", log(0.4))]),
    ]
    assert read([*tokens, entry('"}')], 1) == (None, "one_sided")

    # The generated token is counted even where the alternatives leave it out.
    tokens = live(
        entry("Ne", log(0.9), [("Ja", log(0.1)), ("X", log(0.5))]), entry("in")
    )
    assert close(read(tokens, 0), 0.1)

    # Without a `bytes` key the token text is used.
    alternatives = [("Ja", log(0.6)), ("Ne", log(0.4))]
    tokens = [
        *(entry(t, with_bytes=False) for t in ("{", ' "', "a", '":', ' "')),
        entry("Ja", log(0.6), alternatives, with_bytes=False),
        entry('"}', with_bytes=False),
    ]
    assert close(read(tokens, 1), 0.6)

    # The position has to be the answer's: if the token there does not spell the answer
    # that was given, nothing read there is trusted.
    alternatives = [("Ja", log(0.8)), ("Ne", log(0.2))]
    assert read(live(entry("Ja", log(0.8), alternatives)), 0) == (
        None,
        "answer_token_mismatch",
    )
    assert read(live(entry("Ja", log(0.8), alternatives)), 1, field="absent") == (
        None,
        "position_not_found",
    )
    # A key quoted earlier in the reply is not the answer: the last occurrence is.
    decoy = [
        entry('{"begruendung": "siehe '),
        entry('"a": "'),
        entry("Nein", log(0.9), [("Nein", log(0.9)), ("Ja", log(0.1))]),
        entry('" oben", "a": "'),
        entry("Ja", log(0.8), [("Ja", log(0.8)), ("Nein", log(0.2))]),
        entry('"}'),
    ]
    assert close(read(decoy, 1), 0.8)
    print(
        "ok  probabilities: split mass, ties, one-sided -> none, exact answer tokens,\n"
        "    lead-in whitespace, position checked against the answer"
    )


def check_requests(tmp: Path) -> None:
    config = jp.load_judge_config(mock_judge(tmp, "mock-logprobs"))
    payload = jc.request_payload(config, "S", "U", {"type": "object"})
    assert payload["temperature"] == 0 and payload["seed"] == 0
    assert payload["logprobs"] is True and payload["top_logprobs"] == 20
    assert payload["response_format"]["json_schema"]["schema"] == {"type": "object"}
    assert [m["role"] for m in payload["messages"]] == ["system", "user"]
    bare = jp.load_judge_config(
        mock_judge(
            tmp,
            "mock-bare",
            temperature=None,
            seed=None,
            logprobs=False,
            extra_body={"reasoning_effort": "low"},
        )
    )
    payload = jc.request_payload(bare, "S", "U", {})
    assert not {"temperature", "seed", "logprobs", "top_logprobs"} & set(payload)
    assert payload["reasoning_effort"] == "low"

    os.environ.pop(BASE_URL_ENV, None)
    refused(lambda: jc.endpoint(config), BASE_URL_ENV)
    os.environ[BASE_URL_ENV] = "http://127.0.0.1:1/v1/"
    url, headers = jc.endpoint(config)
    assert url == "http://127.0.0.1:1/v1/chat/completions"
    assert "Authorization" not in headers, "no key set, so no header sent"
    print(
        "ok  requests: null keys left out, extra_body merged, endpoint from env names"
    )


def as_expected(record: dict, system: str, user: str, labels: tuple) -> list:
    """Assert a result is what the mock generated for that exact prompt; return the cases.

    The mock derives each answer and its alternatives from the system message, the user
    message and the label, so this fails for a client that sent another prompt, filed an
    answer under the wrong label, or read P(yes) by another rule.
    """
    seen = []
    for label in labels:
        expected = mock.expected_answer(system, user, label)
        assert record["labels"][label] == int(expected.answer), (label, expected)
        p_yes = record["p_yes"][label]
        if expected.p_yes is None:
            assert p_yes is None, (label, expected, p_yes)
            assert record["p_yes_missing"][label] == "one_sided", (label, expected)
        else:
            assert p_yes is not None and math.isclose(
                p_yes, expected.p_yes, abs_tol=1e-9
            ), (label, expected, p_yes)
            assert label not in record["p_yes_missing"]
        seen.append(expected)
    return seen


def run_as_expected(run: SimpleNamespace, results: list) -> list:
    """Every answered item of a run against what the mock generated for each request."""
    seen = []
    for index, result in enumerate(results):
        if result is None or result["status"] != "ok":
            continue
        for ask in run.asks:
            seen += as_expected(
                result, run.system, je.user_message(run, index, ask), ask.labels
            )
    return seen


def expected_counts(seen: list) -> dict:
    """What summarise must report for a set of the mock's answers."""
    return {
        "n_label_probabilities": sum(1 for e in seen if e.p_yes is not None),
        "n_label_probabilities_unreadable": sum(1 for e in seen if e.p_yes is None),
        "n_probability_label_ties": sum(1 for e in seen if e.case == "tie"),
        "n_probability_label_disagreements": sum(
            1 for e in seen if e.case == "below_half"
        ),
    }


def check_item_calls(tmp: Path, ui) -> None:
    """One item against each mock behaviour."""
    labels = ec.LABELS["grounding"]
    url, headers = jc.endpoint(
        SimpleNamespace(base_url_env=BASE_URL_ENV, api_key_env="X", name="m")
    )

    def ask(model: str, user: str, variants=(), system="system"):
        config = jp.load_judge_config(mock_judge(tmp, model), list(variants))
        schema = jp.response_schema("grounding", ui, reasoning=config.reasoning)
        payload = jc.request_payload(config, system, user, schema)
        with httpx.Client() as client:
            return jc.judge_item(client, url, headers, config, payload, labels, ui)

    seen = []
    for variants in ([], ["reasoning"]):
        for number in range(12):
            user = f"item {number}"
            record = ask("mock-logprobs", user, variants)
            assert record["status"] == "ok" and record["requests"] == 1
            assert record["model_returned"] == "mock-logprobs-served"
            assert record["logprobs_returned"] is True
            seen += as_expected(record, "system", user, labels)
            # The evidence behind every probability is in the record, per label.
            for label in labels:
                evidence = record["evidence"][label]
                assert sum(1 for a in evidence["alternatives"] if a["chosen"]) == 1
    # Every case and layout the mock has was met, so each was read correctly above.
    assert {e.case for e in seen} == set(mock.CASES), {e.case for e in seen}
    assert {e.style for e in seen} == set(mock.STYLES)
    assert {e.answer for e in seen if e.case == "tie"} == {True, False}
    # The answers depend on the whole prompt: the same item under another system message.
    other = ask("mock-logprobs", "item 0", system="another system")
    as_expected(other, "another system", "item 0", labels)
    assert (other["labels"], other["p_yes"]) != (
        ask("mock-logprobs", "item 0")["labels"],
        ask("mock-logprobs", "item 0")["p_yes"],
    )

    record = ask("mock-no-logprobs", "item one")
    assert record["status"] == "ok" and record["p_yes"] is None
    assert record["logprobs_returned"] is False and record["evidence"] is None

    by_bucket = {mock.malformed_bucket(f"m{i}"): f"m{i}" for i in range(30)}
    never = ask("mock-malformed", by_bucket[0])
    assert never["status"] == "failed" and never["error_kind"] == "malformed"
    assert never["requests"] == 3 and never["raw"].startswith("Die Antwort lautet")
    assert "labels" not in never and "p_yes" not in never
    second = ask("mock-malformed", by_bucket[1])
    assert second["status"] == "ok" and second["requests"] == 2
    assert "error" not in second
    assert ask("mock-malformed", by_bucket[2])["requests"] == 1

    flaky = ask("mock-flaky", "item one")
    assert flaky["status"] == "ok" and flaky["requests"] == 2
    down = ask("mock-down", "item one")
    assert down["status"] == "failed" and down["error_kind"] == "transport"
    assert "503" in down["error"]
    refused(lambda: ask("mock-forbidden", "item one"), "refused the run")
    print(
        "ok  calls: every mock case and token layout read as generated; no logprobs,\n"
        "    malformed retried then failed, backoff, fatal 401"
    )


def check_runs(tmp: Path, guidelines_dir: Path) -> None:
    """Whole runs through the cache: resume, no second payment, and what is refused."""
    stage("generation")
    labels = ec.LABELS["generation"]
    per_item = len(labels)

    def run_of(model: str, variants=(), **overrides) -> SimpleNamespace:
        config = jp.load_judge_config(
            mock_judge(tmp, model, **overrides), list(variants)
        )
        return je.prepare(
            "generation",
            "annotated",
            config,
            guidelines_dir=guidelines_dir,
            exports=ec.FROZEN_EXPORTS,
        )

    def requests() -> int:
        return mock.Handler.calls["requests"]

    # The reference asks one label per request: as many asks as the task has labels, one
    # system prompt for all of them, and the question appended to the item.
    run = run_of("mock-logprobs")
    assert [(ask.name, ask.labels) for ask in run.asks] == [
        (la, (la,)) for la in labels
    ]
    assert run.system_prompt_sha256 == jp.sha256_text(run.system)
    for index, item in enumerate(run.messages):
        users = [je.user_message(run, index, ask) for ask in run.asks]
        assert len(set(users)) == per_item
        # Everything the requests of one item share comes first, and whole: the prefix a
        # server-side cache can reuse is the system prompt plus the item.
        for ask, user in zip(run.asks, users):
            assert user.startswith(item) and user != item
            assert user.removeprefix(item) == ask.suffix
            assert f"[{ask.name}]" in ask.suffix
    joint = run_of("mock-logprobs", ["joint"])
    assert [(ask.name, ask.labels, ask.suffix) for ask in joint.asks] == [
        ("all", labels, "")
    ]
    assert joint.messages == run.messages
    assert joint.system_prompt_sha256 != run.system_prompt_sha256
    assert joint.response_schema_sha256 != run.response_schema_sha256

    # The dry run renders everything and sends nothing - and counts every request.
    before = requests()
    count, _ = jc.token_counter()
    for dry, n_requests, how in (
        (run, 6 * per_item, f"{per_item} per item: one per label"),
        (joint, 6, "1 per item: all labels in one"),
    ):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            je.dry_run(dry)
        assert "items to judge:        6" in err.getvalue(), err.getvalue()
        assert f"requests:              {n_requests} ({how})" in err.getvalue()
        total = sum(
            count(dry.system) + count(message) + count(ask.suffix)
            for message in dry.messages
            for ask in dry.asks
        )
        assert f"prompt tokens, total:  {total}\n" in err.getvalue(), err.getvalue()
        assert f"{dry.config.max_tokens * n_requests} in total" in err.getvalue(), (
            err.getvalue()
        )
        assert dry.system in out.getvalue()
        assert je.user_message(dry, 0, dry.asks[0]) in out.getvalue()
        assert not (je.JUDGE_CACHE / dry.prediction_id).exists()
    assert requests() == before, "a dry run must not call the endpoint"

    quiet = contextlib.redirect_stderr(io.StringIO())
    # An interrupted run continues: three items, then the rest, then nothing left to ask.
    with quiet:
        partial = je.execute(run, limit=3, overwrite=False)
    assert [r is not None for r in partial] == [True] * 3 + [False] * 3
    assert requests() == before + 3 * per_item
    with quiet:
        full = je.execute(run, limit=None, overwrite=False)
    assert requests() == before + 6 * per_item, "only the unanswered items were asked"
    with quiet:
        again = je.execute(run, limit=None, overwrite=False)
    assert requests() == before + 6 * per_item, "a re-run must not pay again"
    assert again == full and all(r["status"] == "ok" for r in full)
    # Every request of an item reached the server with the same system prompt.
    systems = {key[1] for key in mock.Handler.calls if key[0] == "mock-logprobs"}
    assert run.system in systems
    for row, result in zip(run.frame.to_dict("records"), full):
        assert result["item"] == row["record_uuid"]
        assert set(result["labels"]) == set(labels)
        assert result["requests"] == per_item
    seen = run_as_expected(run, full)
    assert len(seen) == 6 * per_item
    summary = je.summarise(run, full)
    assert summary["n_answered"] == 6 and summary["n_failed"] == 0
    assert summary["n_requests"] == 6 * per_item
    assert summary["probabilities"] == "token_logprobs"
    assert summary["models_returned"] == ["mock-logprobs-served"]
    # Ties, real disagreements and one-sided answers are counted apart.
    counts = expected_counts(seen)
    assert {key: summary[key] for key in counts} == counts, (summary, counts)
    assert summary["label_probabilities_unreadable_by_reason"] == (
        {"one_sided": counts["n_label_probabilities_unreadable"]}
        if counts["n_label_probabilities_unreadable"]
        else {}
    )
    if counts["n_probability_label_disagreements"]:
        assert math.isclose(summary["max_probability_label_disagreement_margin"], 0.05)

    # The cache holds the evidence, one line per request, and what is filed is read from
    # it - not from the probability written beside it. Overwrite every cached p_yes:
    # nothing changes, and nothing is asked.
    items_path = je.JUDGE_CACHE / run.prediction_id / "items.jsonl"
    records = [json.loads(line) for line in items_path.read_text().splitlines()]
    assert len(records) == 6 * per_item
    assert Counter(r["ask"] for r in records) == dict.fromkeys(labels, 6)
    for record in records:
        assert set(record["evidence"]) == {record["ask"]}
        record["p_yes"] = dict.fromkeys(record["p_yes"], 0.123)
    items_path.write_text("".join(json.dumps(r) + "\n" for r in records))
    with quiet:
        assert je.execute(run, limit=None, overwrite=False) == full
    assert requests() == before + 6 * per_item

    # A line cut short by a kill mid-append does not stop the resume: it is dropped with a
    # warning and that one request is asked again.
    whole = items_path.read_text()
    items_path.write_text(whole[: whole.rstrip("\n").rindex("\n") + 40])
    warned = io.StringIO()
    with contextlib.redirect_stderr(warned):
        assert je.execute(run, limit=None, overwrite=False) == full
    assert "do not parse" in warned.getvalue()
    assert requests() == before + 6 * per_item + 1
    lines = items_path.read_text().splitlines()
    assert len([json.loads(line) for line in lines]) == 6 * per_item
    with quiet:
        je.execute(run, limit=None, overwrite=False)
    assert requests() == before + 6 * per_item + 1

    # The joint variant: one request per item for all labels, its own run and cache.
    asked = requests()
    with quiet:
        together = je.execute(joint, limit=None, overwrite=False)
    assert requests() == asked + 6
    assert len(run_as_expected(joint, together)) == 6 * per_item
    assert je.summarise(joint, together)["n_requests"] == 6
    joint_lines = (je.JUDGE_CACHE / joint.prediction_id / "items.jsonl").read_text()
    assert {json.loads(line)["ask"] for line in joint_lines.splitlines()} == {"all"}

    # Another run's results are never continued. The same config pointed at another
    # server is another run ...
    here = os.environ[BASE_URL_ENV]
    os.environ[BASE_URL_ENV] = "http://127.0.0.1:1/v1"
    with quiet:
        refused(lambda: je.execute(run, limit=None, overwrite=False), "endpoint")
    os.environ[BASE_URL_ENV] = here
    # ... and so is evidence located by another version of the extractor ...
    version, jc.EXTRACTOR_VERSION = jc.EXTRACTOR_VERSION, jc.EXTRACTOR_VERSION + 1
    with quiet:
        refused(
            lambda: je.execute(run, limit=None, overwrite=False), "extractor_version"
        )
    jc.EXTRACTOR_VERSION = version
    # ... or a changed prompt, config or input.
    changed = run_of("mock-logprobs")
    changed.system_prompt_sha256 = jp.sha256_text("another prompt")
    asked = requests()
    with quiet:
        refused(
            lambda: je.execute(changed, limit=None, overwrite=False), "system_prompt"
        )
        je.execute(changed, limit=None, overwrite=True)
    assert requests() == asked + 6 * per_item, "--overwrite starts the run again"
    # A variant is a different run with its own cache, not a refusal.
    reasoning = run_of("mock-logprobs", ["reasoning"])
    assert (
        reasoning.prediction_id == "judge-mock-logprobs-reasoning-generation-annotated"
    )
    with quiet:
        results = je.execute(reasoning, limit=None, overwrite=False)
    assert len(run_as_expected(reasoning, results)) == 6 * per_item

    # Failures are recorded per item, summarised by kind, and asked again on the next run.
    # An item is answered only if every one of its requests was; the requests that did
    # succeed stay cached, and only the ones that failed are asked again. (Joint here, so
    # that some items fail and some do not; the per-request form is in the output check.)
    malformed = run_of("mock-malformed", ["joint"])
    with quiet:
        first = je.execute(malformed, limit=None, overwrite=False)
    failed = [r for r in first if r["status"] == "failed"]
    assert failed and len(failed) < 6, "the fixture should give both outcomes"
    summary = je.summarise(malformed, first)
    assert summary["failures_by_kind"] == {"malformed": len(failed)}
    assert summary["n_answered"] + summary["n_failed"] == 6
    asked = requests()
    with quiet:
        je.execute(malformed, limit=None, overwrite=False)
    assert requests() == asked + 3 * len(failed), (
        "only the failed items are asked again"
    )

    no_logprobs = run_of("mock-no-logprobs")
    with quiet:
        results = je.execute(no_logprobs, limit=None, overwrite=False)
    summary = je.summarise(no_logprobs, results)
    assert summary["probabilities"] == "absent_endpoint_returned_no_logprobs"
    assert summary["n_label_probabilities"] == 0
    not_requested = run_of("mock-logprobs-off", logprobs=False)
    with quiet:
        results = je.execute(not_requested, limit=None, overwrite=False)
    assert je.summarise(not_requested, results)["probabilities"] == "not_requested"

    # A dead endpoint stops the run instead of grinding through every item.
    stage("retrieval")
    config = jp.load_judge_config(mock_judge(tmp, "mock-down", max_attempts=1))
    down = je.prepare(
        "retrieval",
        "annotated",
        config,
        guidelines_dir=guidelines_dir,
        exports=ec.FROZEN_EXPORTS,
    )
    with quiet:
        refused(lambda: je.execute(down, limit=None, overwrite=False), "in a row")

    # Guards before any request.
    placeholder = je.prepare(
        "generation",
        "annotated",
        jp.load_judge_config("open-mid"),
        guidelines_dir=guidelines_dir,
        exports=ec.FROZEN_EXPORTS,
    )
    refused(lambda: je.execute(placeholder, limit=None, overwrite=False), "placeholder")
    csv_path = pe.PREDICT_INPUTS / "annotated" / "generation.csv"
    csv_path.write_text(csv_path.read_text() + "x,y,z,gesundheit\n")
    refused(lambda: run_of("mock-logprobs"), "does not match its sidecar")
    print(
        "ok  runs: one label per request behind a shared prefix, dry run counts every\n"
        "    request and sends nothing, resume, no second payment, evidence cached and\n"
        "    re-read, torn cache line survived, another endpoint or extractor refused"
    )


def main() -> int:
    ui = jp.ui_catalog()
    jc.BACKOFF_BASE_S = 0.01
    server = mock.start()
    # Inside the workspace (tmp/ is gitignored): the staging guard words its refusals
    # relative to the workspace root.
    (ROOT / "tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as scratch:
        tmp = Path(scratch)
        # Everything the judge reads or writes under data/ is redirected to the scratch dir.
        pe.PREDICT_INPUTS = tmp / "data" / "eval-inputs" / "predict"
        je.JUDGE_CACHE = tmp / "data" / "eval-inputs" / "judge"
        guidelines_dir = tmp / "guidelines"
        guidelines_dir.mkdir()
        prompt_checks.stand_in_guidelines(guidelines_dir)

        check_parsing(ui)
        check_probabilities(ui)
        check_requests(tmp)
        os.environ[BASE_URL_ENV] = f"http://127.0.0.1:{server.server_port}/v1"
        check_item_calls(tmp, ui)
        check_runs(tmp, guidelines_dir)
    server.shutdown()
    print("all judge client checks passed (against the local mock only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
