#!/usr/bin/env python3
"""Checks on the LLM judge's endpoint side, against the local mock. Plain asserts, no pytest:

    .venv/bin/python tests/eval/check_judge_client.py

Covers answer parsing, P(yes) from token logprobs, retry and failure handling, the per-run
cache (resume, no second payment, refusal of another run's results) and the dry run.
Nothing leaves this machine: the only endpoint is tests/eval/mock_openai_server.py on
127.0.0.1, and every item is made up.

What this does NOT establish: how a real tokeniser splits the answer, or what a real
endpoint returns as alternatives under structured output. The mock varies token boundaries
on purpose, but it is a stand-in for the contract, not for a model.
"""

from __future__ import annotations

import contextlib
import io
import math
import os
import sys
import tempfile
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
    for bad, why in (
        (None, "no content"),
        ("", "empty"),
        ("Antwort: " + good, "prose around the object"),
        ("```json\n" + good + "\n```", "a code fence"),
        ('["Ja", "Nein", "Nein"]', "not an object"),
        (good.replace(', "misleading": "nein "', ""), "a label missing"),
        (good.replace("}", ', "extra": "Ja"}'), "a field nobody asked for"),
        (good.replace('"Ja"', '"Vielleicht"'), "a third option"),
        (good.replace('"Ja"', "true"), "a boolean instead of the option"),
        (with_reasoning, "reasoning when none was asked for"),
    ):
        try:
            jc.parse_answer(bad, labels, ui, reasoning=False)
        except jc.MalformedOutput:
            continue
        raise AssertionError(f"parsed a reply with {why}")
    print("ok  parsing: the schema's object or a failure, nothing inferred")


def check_probabilities(ui) -> None:
    def entry(token, logprob=-0.01, alternatives=(), with_bytes=True):
        def one(text, value):
            item = {"token": text, "logprob": value}
            if with_bytes:
                item["bytes"] = list(text.encode("utf-8"))
            return item

        return {
            **one(token, logprob),
            "top_logprobs": [one(t, v) for t, v in alternatives],
        }

    log = math.log
    for with_bytes in (True, False):
        tokens = [
            entry('{"', with_bytes=with_bytes),
            entry("a", with_bytes=with_bytes),
            entry('":', with_bytes=with_bytes),
            # Opening quote on the answer token; yes-mass split over two spellings.
            entry(
                ' "Ja',
                log(0.6),
                [
                    (' "Ja', log(0.6)),
                    (' "ja', log(0.1)),
                    (' "Nein', log(0.2)),
                    (" {", log(0.1)),
                ],
                with_bytes,
            ),
            entry('", "b": "', with_bytes=with_bytes),
            # Answer split in two; the chosen token is missing from its own alternatives.
            entry("N", log(0.9), [("J", log(0.1)), ("X", log(0.5))], with_bytes),
            entry('ein", "c": "', with_bytes=with_bytes),
            # No alternatives at all: the chosen token alone.
            entry("Ja", log(0.99), with_bytes=with_bytes),
            entry('"}', with_bytes=with_bytes),
        ]
        p_yes = jc.label_probabilities(tokens, ("a", "b", "c", "absent"), ui)
        assert math.isclose(p_yes["a"], 0.7 / 0.9), p_yes
        assert math.isclose(p_yes["b"], 0.1 / 1.0), p_yes
        assert p_yes["c"] == 1.0, p_yes
        assert p_yes["absent"] is None

    # A key quoted inside the reasoning text is not the answer: the last occurrence wins.
    decoy = [
        entry('{"begruendung": "siehe '),
        entry('"a": "'),
        entry("Nein", log(0.9), [("Ja", log(0.1))]),
        entry('" oben", "a": "'),
        entry("Ja", log(0.8), [("Nein", log(0.2))]),
        entry('"}'),
    ]
    assert math.isclose(jc.label_probabilities(decoy, ("a",), ui)["a"], 0.8)
    print("ok  probabilities: P(yes) at the answer token, across token boundaries")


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


def check_item_calls(tmp: Path, ui) -> None:
    """One item against each mock behaviour."""
    labels = ec.LABELS["grounding"]
    url, headers = jc.endpoint(
        SimpleNamespace(base_url_env=BASE_URL_ENV, api_key_env="X", name="m")
    )

    def ask(model: str, user: str, **overrides):
        config = jp.load_judge_config(mock_judge(tmp, model, **overrides))
        schema = jp.response_schema("grounding", ui, reasoning=config.reasoning)
        payload = jc.request_payload(config, "system", user, schema)
        with httpx.Client() as client:
            return jc.judge_item(client, url, headers, config, payload, labels, ui)

    for reasoning in (False, True):
        overrides = {"reasoning": True, "max_tokens": 512} if reasoning else {}
        for user in ("item one", "item two", "item three"):
            record = ask("mock-logprobs", user, **overrides)
            assert record["status"] == "ok" and record["requests"] == 1
            assert record["model_returned"] == "mock-logprobs-served"
            assert record["logprobs_returned"] is True
            for label in labels:
                answer, p_yes = mock.expected_answer(user, label)
                assert record["labels"][label] == int(answer)
                assert math.isclose(record["p_yes"][label], p_yes, abs_tol=1e-9), (
                    label,
                    record["p_yes"][label],
                    p_yes,
                )

    record = ask("mock-no-logprobs", "item one")
    assert record["status"] == "ok" and record["p_yes"] is None
    assert record["logprobs_returned"] is False

    by_bucket = {mock._digest(f"m{i}") % 3: f"m{i}" for i in range(30)}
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
        "ok  calls: logprobs or none, malformed retried then failed, backoff, fatal 401"
    )


def check_runs(tmp: Path, guidelines_dir: Path) -> None:
    """Whole runs through the cache: resume, no second payment, and what is refused."""
    stage("generation")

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

    # The dry run renders everything and sends nothing.
    run = run_of("mock-logprobs")
    before = requests()
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        je.dry_run(run)
    assert requests() == before, "a dry run must not call the endpoint"
    assert "items to judge:        6" in err.getvalue(), err.getvalue()
    assert "prompt tokens, total:" in err.getvalue()
    assert run.messages[0] in out.getvalue() and run.system in out.getvalue()
    assert not (je.JUDGE_CACHE / run.prediction_id).exists()

    quiet = contextlib.redirect_stderr(io.StringIO())
    # An interrupted run continues: three items, then the rest, then nothing left to ask.
    with quiet:
        partial = je.execute(run, limit=3, overwrite=False)
    assert [r is not None for r in partial] == [True] * 3 + [False] * 3
    assert requests() == before + 3
    with quiet:
        full = je.execute(run, limit=None, overwrite=False)
    assert requests() == before + 6, "only the three unanswered items were asked"
    with quiet:
        again = je.execute(run, limit=None, overwrite=False)
    assert requests() == before + 6, "a re-run must not pay again"
    assert again == full and all(r["status"] == "ok" for r in full)
    for row, result in zip(run.frame.to_dict("records"), full):
        assert result["item"] == row["record_uuid"]
    summary = je.summarise(run, full)
    assert summary["n_answered"] == 6 and summary["n_failed"] == 0
    assert summary["probabilities"] == "token_logprobs"
    assert summary["n_probability_label_disagreements"] == 0
    assert summary["n_label_probabilities_unreadable"] == 0
    assert summary["models_returned"] == ["mock-logprobs-served"]

    # Another run's results are never continued: a changed prompt, config or input refuses.
    changed = run_of("mock-logprobs")
    changed.system += "\nGeändert."
    with quiet:
        refused(
            lambda: je.execute(changed, limit=None, overwrite=False), "system_prompt"
        )
        je.execute(changed, limit=None, overwrite=True)
    assert requests() == before + 12, "--overwrite starts the run again"
    # A variant is a different run with its own cache, not a refusal.
    reasoning = run_of("mock-logprobs", ["reasoning"])
    assert (
        reasoning.prediction_id == "judge-mock-logprobs-reasoning-generation-annotated"
    )
    with quiet:
        assert all(
            r["status"] == "ok"
            for r in je.execute(reasoning, limit=None, overwrite=False)
        )

    # Failures are recorded per item, summarised by kind, and asked again on the next run.
    malformed = run_of("mock-malformed")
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
        "ok  runs: dry run sends nothing, resume, no second payment, failures re-asked"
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
