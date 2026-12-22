#!/usr/bin/env python3
"""Checks that a filed LLM-judge run scores through the existing path. Plain asserts:

    PRAGMATA_EVAL_SRC=<eval pin>/src .venv/bin/python tests/eval/check_judge_output.py

Runs the judge against the local mock for all three tasks into a scratch data tree, checks
the directory it files - one row per item whether the labels were asked one per request
(the reference) or all in one (`joint`), and the full-record variant's join - and then
scores it with `score_synthetic_predictions.py --judge`, i.e. `pragmata eval score
--prediction-id` at the eval pin. Grounding must come out scored:
a judge answers all five labels, so the `evaluator_labels_incomplete` path does not apply.

Every item is made up and nothing leaves this machine. Without PRAGMATA_EVAL_SRC the
layout checks still run and the scoring proof is reported as SKIPPED.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

import check_judge_client as client_checks
import check_judge_prompt as prompt_checks
import eval_common as ec
import judge_client as jc
import judge_evaluators as je
import judge_output as jo
import judge_prompt as jp
import mock_openai_server as mock
import predict_evaluators as pe
import score_synthetic_predictions as scorer
import workspace as ws

POPULATION = "annotated"


def judge(tmp: Path, guidelines_dir: Path, task: str, model: str, variants=()) -> tuple:
    """One whole judge run against the mock: (run, results, summary, filed directory)."""
    config = jp.load_judge_config(client_checks.mock_judge(tmp, model), list(variants))
    run = je.prepare(
        task,
        POPULATION,
        config,
        guidelines_dir=guidelines_dir,
        exports=tmp / "exports",
    )
    with contextlib.redirect_stderr(io.StringIO()):
        results = je.execute(run, limit=None, overwrite=False)
    summary = je.summarise(run, results)
    return run, results, summary, jo.file_run(run, results, summary)


def cells_as_generated(run, predictions, probabilities) -> int:
    """Each filed cell against what the mock generated for that label's own request.

    The answer in predictions.csv; its P(yes) in probabilities.csv as read - a tie as 0.5,
    a P(yes) below 0.5 beside a yes left alone - and a blank where it is one-sided. The
    mock answers by prompt, so a cell filled from another label's request fails here.
    Returns the number of blanks.
    """
    blanks = 0
    for ask in run.asks:
        for row in range(len(run.messages)):
            user = je.user_message(run, row, ask)
            for label in ask.labels:
                expected = mock.expected_answer(run.system, user, label)
                assert predictions.loc[row, label] == int(expected.answer)
                cell = probabilities.loc[row, label]
                if expected.p_yes is None:
                    assert pd.isna(cell)
                    blanks += 1
                else:
                    assert math.isclose(cell, expected.p_yes, abs_tol=1e-9)
    return blanks


def check_layout(tmp: Path, guidelines_dir: Path) -> None:
    quiet = contextlib.redirect_stderr(io.StringIO())
    for task in ec.TASKS:
        before = mock.Handler.calls["requests"]
        run, results, summary, directory = judge(
            tmp, guidelines_dir, task, "mock-logprobs"
        )
        assert directory == ec.PREDICTION_OUTPUTS / (
            f"judge-mock-logprobs-reference-{task}-{POPULATION}"
        )
        assert sorted(p.name for p in directory.iterdir()) == [
            "failures.csv",
            "pragmata_predict.meta.json",
            "predict_provenance.workspace.json",
            "predictions.csv",
            "probabilities.csv",
        ]
        # The reference: one request per label of each item.
        n_requests = len(run.frame) * len(ec.LABELS[task])
        assert [ask.name for ask in run.asks] == list(ec.LABELS[task])
        assert mock.Handler.calls["requests"] == before + n_requests
        assert summary["n_requests"] == n_requests
        assert summary["n_answered"] == len(run.frame) and summary["n_failed"] == 0
        # The cache distinguishes the label: one line per (item, label), and a re-run
        # asks nothing.
        lines = (je.JUDGE_CACHE / run.prediction_id / "items.jsonl").read_text()
        keys = [(r["item"], r["ask"]) for r in map(json.loads, lines.splitlines())]
        assert len(set(keys)) == len(keys) == n_requests
        with quiet:
            assert je.execute(run, limit=None, overwrite=False) == results
        assert mock.Handler.calls["requests"] == before + n_requests

        staged = client_checks.staged_fixture(task)
        text, text_pair = ec.TEXT_COLUMNS[task]
        identity = [c for c in staged.columns if c not in (text, text_pair)]
        labels = list(ec.LABELS[task])
        predictions = pd.read_csv(directory / "predictions.csv")
        probabilities = pd.read_csv(directory / "probabilities.csv")
        for frame in (predictions, probabilities):
            assert list(frame.columns) == ["text", "text_pair", *identity, *labels]
            assert len(frame) == len(staged)
            assert list(frame["text"]) == list(staged[text])
            assert list(frame["record_uuid"]) == list(staged["record_uuid"])
        blanks = cells_as_generated(run, predictions, probabilities)
        assert blanks == summary["n_label_probabilities_unreadable"] > 0
        assert not (
            (probabilities[labels] == 1.0) | (probabilities[labels] == 0.0)
        ).any(axis=None), "a one-sided reading must be blank, never a hard 0 or 1"
        failures = pd.read_csv(directory / "failures.csv")
        assert failures.empty
        assert list(failures.columns) == [*identity, *jo.FAILURE_COLUMNS]

        meta = json.loads((directory / "pragmata_predict.meta.json").read_text())
        assert sorted(meta) == ["created_at", "run_id", "task", "unlabeled_data_path"]
        assert meta["task"] == task

        record = json.loads(
            (directory / "predict_provenance.workspace.json").read_text()
        )
        assert record["predictor"] == "llm_judge" and record["task"] == task
        assert record["judge_id"] == record["evaluator_run_id"] == run.judge_id
        assert record["population"] == POPULATION
        assert record["judge_config"]["sha256"] == run.config.sha256
        assert record["judge_config"]["values"]["model"] == "mock-logprobs"
        assert record["model_requested"] == "mock-logprobs"
        assert record["models_returned"] == ["mock-logprobs-served"]
        assert record["prompt"]["scaffold_sha256"] == ws.sha256_file(jp.SCAFFOLD)
        assert record["prompt"]["system_prompt_sha256"] == jp.sha256_text(run.system)
        assert record["prompt"]["extractor_version"] == jc.EXTRACTOR_VERSION
        assert record["prompt"]["asks"] == labels
        assert record["judge_config"]["values"]["joint"] is False
        assert [g["sha256"] for g in record["guidelines"]] == [
            d.sha256 for d in run.guidelines.values()
        ]
        assert record["few_shot"] == {"ids_sha256": None, "items": []}
        assert record["input_csv_sha256"] == ws.sha256_file(run.csv_path)
        assert record["probabilities"] == "token_logprobs"
        assert record["generated_at"] and record["counts"] == summary
        assert record["evaluator_label_names"] == labels
    print(
        "ok  layout: one request per label, one row per item; predictions, "
        "probabilities,\n    failures, meta and provenance per task"
    )


def check_other_cases(tmp: Path, guidelines_dir: Path) -> None:
    # No logprobs from the endpoint: predictions only, and the record says which case.
    _run, _results, _summary, directory = judge(
        tmp, guidelines_dir, "generation", "mock-no-logprobs"
    )
    assert not (directory / "probabilities.csv").exists()
    record = json.loads((directory / "predict_provenance.workspace.json").read_text())
    assert record["probabilities"] == "absent_endpoint_returned_no_logprobs"
    assert "probabilities.csv" not in record["files"]

    # Items with no usable answer are failure rows - not predictions, and not dropped. An
    # item is answered only if every one of its requests was; the failure row names the
    # labels that got no answer, and a re-run asks only for those.
    quiet = contextlib.redirect_stderr(io.StringIO())
    some_partial = some_answered = False
    for task in ec.TASKS:
        run, results, summary, directory = judge(
            tmp, guidelines_dir, task, "mock-malformed"
        )
        never = {
            (row, ask.name)
            for row in range(len(run.messages))
            for ask in run.asks
            if mock.malformed_bucket(je.user_message(run, row, ask)) == 0
        }
        failed_rows = sorted({row for row, _ in never})
        assert failed_rows, f"{task}: the fixture should produce failures"
        assert [i for i, r in enumerate(results) if r["status"] != "ok"] == failed_rows
        some_answered |= len(failed_rows) < len(run.frame)
        some_partial |= any(
            sum(1 for r, _ in never if r == row) < len(run.asks) for row in failed_rows
        )
        failures = pd.read_csv(directory / "failures.csv")
        predictions = pd.read_csv(directory / "predictions.csv")
        assert len(failures) == len(failed_rows) == summary["n_failed"]
        assert len(predictions) + len(failures) == len(run.frame)
        assert set(failures["error_kind"]) == {"malformed"}
        assert not predictions[list(ec.LABELS[task])].isna().any().any()
        keys = list(ec.ITEM_KEYS[task])
        assert list(map(tuple, failures[keys].astype(str).values)) == list(
            map(tuple, run.frame[keys].iloc[failed_rows].astype(str).values)
        ), "a failure row carries its item's keys"
        assert not set(map(tuple, failures[keys].astype(str).values)) & set(
            map(tuple, predictions[keys].astype(str).values)
        )
        for row, error, raw in zip(failed_rows, failures["error"], failures["raw"]):
            named = {ask for r, ask in never if r == row}
            assert {part.split(":")[0] for part in error.split("; ")} == named, error
            assert raw.count("Die Antwort lautet") == len(named), raw
        asked = mock.Handler.calls["requests"]
        with quiet:
            je.execute(run, limit=None, overwrite=False)
        assert mock.Handler.calls["requests"] == (
            asked + run.config.max_attempts * len(never)
        ), "only the requests that failed are asked again"
    assert some_partial, "the fixture should fail some but not all labels of an item"
    assert some_answered, "the fixture should leave some items answered"

    # A few-shot example is shown to the judge and therefore neither judged nor filed.
    rows = [
        {
            "record_uuid": "uuid-0",
            "annotator_id": annotator,
            "response_status": "submitted",
            "calibration": True,
            "query": "Erfundene Anfrage 0: Was sagt die Studie 0?",
            "answer": "Erfundene Antwort 0 mit Verweis [1].",
            **dict.fromkeys(ec.LABELS["generation"], True),
        }
        for annotator in ("a1", "a2")
    ]
    (tmp / "exports" / "gesundheit").mkdir(parents=True)
    pd.DataFrame(rows).to_csv(
        tmp / "exports" / "gesundheit" / "generation.csv", index=False
    )
    ids = tmp / "few_shot_ids.yaml"
    ids.write_text("generation:\n  - {record_uuid: uuid-0}\n")
    committed, jp.FEW_SHOT_IDS = jp.FEW_SHOT_IDS, ids
    try:
        run, _results, summary, directory = judge(
            tmp, guidelines_dir, "generation", "mock-logprobs", ["few-shot"]
        )
    finally:
        jp.FEW_SHOT_IDS = committed
    assert directory.name == "judge-mock-logprobs-few-shot-generation-annotated"
    assert summary["n_few_shot_excluded"] == 1 and summary["n_answered"] == 5
    assert "uuid-0" not in set(
        pd.read_csv(directory / "predictions.csv")["record_uuid"]
    )
    assert "Erfundene Anfrage 0" in run.system
    record = json.loads((directory / "predict_provenance.workspace.json").read_text())
    assert record["few_shot"] == {
        "ids_sha256": ws.sha256_file(ids),
        "items": ["uuid-0"],
    }
    print(
        "ok  cases: no logprobs -> no probabilities file; a partly answered item is a "
        "failure\n    row naming its gaps, and only those are re-asked; few-shot excluded"
    )


def check_full_record(tmp: Path, guidelines_dir: Path) -> None:
    """The supporting field is joined from the staged corpus population by record_uuid."""
    refuse = client_checks.refused
    refuse(
        lambda: judge(
            tmp, guidelines_dir, "grounding", "mock-logprobs", ["full-record"]
        ),
        "POPULATION=corpus",
    )
    # A corpus population holding the same made-up records, plus one that was never
    # annotated - the lookup is by identity, not by position.
    for task in ("grounding", "generation"):
        frame = client_checks.staged_fixture(task)
        extra = frame.iloc[[0]].assign(record_uuid="uuid-unannotated")
        pe.write_staged(
            pe.PREDICT_INPUTS / "corpus" / f"{task}.csv",
            pd.concat([extra, frame.iloc[::-1]]),
            {"task": task, "population": "corpus"},
        )
    expected = {
        "retrieval": ("Generierte Antwort", "Erfundene Antwort {q} mit Verweis [1]."),
        "grounding": ("Anfrage", "Erfundene Anfrage {q}: Was sagt die Studie {q}?"),
        "generation": ("Kontextsammlung", "[1] Erfundener Kontext {q}."),
    }
    scaffold = jp.load_scaffold()
    for task, (label, text) in expected.items():
        run, _results, _summary, directory = judge(
            tmp, guidelines_dir, task, "mock-logprobs", ["full-record"]
        )
        assert directory.name == f"judge-mock-logprobs-full-record-{task}-{POPULATION}"
        for row, message in zip(run.frame.to_dict("records"), run.messages):
            q = row["record_uuid"].removeprefix("uuid-")
            field = (
                f'<feld name="{label}" rolle="{scaffold["supporting_role"]}">\n'
                f"{text.format(q=q)}\n</feld>"
            )
            assert message.endswith(field), (task, message)
        # Shown to the judge, not filed: the prediction keeps the staged population's columns.
        reference = (
            ec.PREDICTION_OUTPUTS / f"judge-mock-logprobs-reference-{task}-{POPULATION}"
        )
        for name in ("predictions.csv", "probabilities.csv"):
            assert list(pd.read_csv(directory / name).columns) == list(
                pd.read_csv(reference / name).columns
            )
        record = json.loads(
            (directory / "predict_provenance.workspace.json").read_text()
        )
        source_task, _column = je.SUPPORTING_SOURCE[task]
        source = pe.PREDICT_INPUTS / "corpus" / f"{source_task}.csv"
        assert record["supporting"]["field"] == jp.SUPPORTING_FIELD[task]
        assert record["supporting"]["sha256"] == ws.sha256_file(source)
        assert jp.shown(source) in [i["path"] for i in record["inputs"]]
        assert record["judge_config"]["values"]["full_record"] is True

    # With few-shot, the example carries its supporting field too.
    committed, jp.FEW_SHOT_IDS = jp.FEW_SHOT_IDS, tmp / "few_shot_ids.yaml"
    try:
        run, *_ = judge(
            tmp,
            guidelines_dir,
            "generation",
            "mock-logprobs",
            ["few-shot", "full-record"],
        )
    finally:
        jp.FEW_SHOT_IDS = committed
    examples = run.system.split(f"# {scaffold['headings']['examples']}")[1]
    assert "[1] Erfundener Kontext 0." in examples and len(run.frame) == 5

    # An item without a corpus record stops the run; it is not judged on less.
    frame = client_checks.staged_fixture("grounding")
    pe.write_staged(
        pe.PREDICT_INPUTS / "corpus" / "grounding.csv",
        frame[frame["record_uuid"] != "uuid-3"],
        {"task": "grounding", "population": "corpus"},
    )
    refuse(
        lambda: judge(
            tmp, guidelines_dir, "generation", "mock-logprobs", ["full-record"]
        ),
        "1 of 6 generation item(s)",
    )
    print(
        "ok  full record: supporting field joined by record_uuid, marked, never filed"
    )


def check_joint(tmp: Path, guidelines_dir: Path) -> None:
    """All labels in one request files the same one-row-per-item layout as the reference."""
    for task in ec.TASKS:
        labels = list(ec.LABELS[task])
        before = mock.Handler.calls["requests"]
        run, _results, summary, directory = judge(
            tmp, guidelines_dir, task, "mock-logprobs", ["joint"]
        )
        assert directory.name == f"judge-mock-logprobs-joint-{task}-{POPULATION}"
        n_items = len(run.frame)
        assert [ask.name for ask in run.asks] == ["all"]
        assert list(run.asks[0].schema["properties"]) == labels
        assert mock.Handler.calls["requests"] == before + n_items
        assert summary["n_requests"] == n_items
        assert summary["n_answered"] == n_items and summary["n_failed"] == 0

        reference = ec.PREDICTION_OUTPUTS / (
            f"judge-mock-logprobs-reference-{task}-{POPULATION}"
        )
        assert sorted(p.name for p in directory.iterdir()) == sorted(
            p.name for p in reference.iterdir()
        )
        predictions = pd.read_csv(directory / "predictions.csv")
        probabilities = pd.read_csv(directory / "probabilities.csv")
        for name, frame in (
            ("predictions", predictions),
            ("probabilities", probabilities),
        ):
            assert list(frame.columns) == list(
                pd.read_csv(reference / f"{name}.csv").columns
            )
            assert len(frame) == n_items
        blanks = cells_as_generated(run, predictions, probabilities)
        assert blanks == summary["n_label_probabilities_unreadable"]
        record = json.loads(
            (directory / "predict_provenance.workspace.json").read_text()
        )
        assert record["judge_config"]["values"]["joint"] is True
        assert record["prompt"]["asks"] == ["all"]
        # With failures too: one request fails, one item fails. (Scored below.)
        judge(tmp, guidelines_dir, task, "mock-malformed", ["joint"])
    print("ok  joint: one request per item for all labels, same one-row-per-item files")


def score(tmp: Path, *arguments: str) -> list[dict]:
    """Run the scorer's own main() on the scratch tree; return the CSV it wrote."""
    out_dir = tmp / "reports"
    argv = [
        "score_synthetic_predictions.py",
        "--out-dir",
        str(out_dir),
        "--allow-dirty",
    ]
    before = set(out_dir.glob("*.csv")) if out_dir.exists() else set()
    sys.argv = [*argv, *arguments]
    with contextlib.redirect_stderr(io.StringIO()):
        assert scorer.main() == 0
    (written,) = set(out_dir.glob("*.csv")) - before
    with written.open(encoding="utf-8") as handle:
        return [{"file": written.name, **row} for row in csv.DictReader(handle)]


def check_scoring(tmp: Path) -> None:
    judge_id = "judge-mock-logprobs-reference"
    rows = score(tmp, "--population", POPULATION, "--judge", judge_id)
    assert rows[0]["file"] == f"judge_metric_estimates.{POPULATION}.{judge_id}.csv"
    by_task = {task: [r for r in rows if r["task"] == task] for task in ec.TASKS}
    for task, task_rows in by_task.items():
        assert task_rows, f"{task}: no rows"
        for row in task_rows:
            assert row["status"] != "evaluator_labels_incomplete", (task, row)
            assert row["evaluator_run_id"] == judge_id
            assert row["prediction_id"] == f"{judge_id}-{task}-{POPULATION}"
            assert int(row["n_examples"]) == 6, (task, row)
            assert row["point"] or row["status"] == "undefined_no_denominator", row
    # A rate the score report must reproduce from predictions.csv: the share of answers
    # with at least one supported claim is support_present's mean over the six items.
    grounding = pd.read_csv(
        ec.PREDICTION_OUTPUTS / f"{judge_id}-grounding-{POPULATION}" / "predictions.csv"
    )
    points = {float(r["point"]) for r in by_task["grounding"] if r["point"]}
    assert any(
        math.isclose(p, grounding["support_present"].mean(), abs_tol=1e-6)
        for p in points
    )

    # Partial retrieval panels - a chunk that failed - are dropped by the scorer's own
    # completeness rule rather than scored short.
    failing = "judge-mock-malformed-joint"
    rows = [r for r in score(tmp, "--judge", failing) if r["task"] == "retrieval"]
    assert rows and all(int(r["n_panels_skipped"]) > 0 for r in rows), rows

    # The fine-tuned evaluators' default run never picks a judge's directory up, and a
    # judge's directory cannot be scored into the evaluators' file by naming it.
    client_checks.refused(lambda: score(tmp), "no prediction directory")
    client_checks.refused(
        lambda: score(tmp, "--prediction-id", f"{judge_id}-grounding-{POPULATION}"),
        "pass --judge",
    )
    print(
        "ok  scoring: all three tasks score via `eval score --prediction-id`, grounding too"
    )


def main() -> int:
    jc.BACKOFF_BASE_S = 0.01
    server = mock.start()
    os.environ[client_checks.BASE_URL_ENV] = f"http://127.0.0.1:{server.server_port}/v1"
    (ROOT / "tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as scratch:
        tmp = Path(scratch)
        # The whole data tree is redirected to the scratch dir - the staged inputs, the
        # judge cache, and pragmata's tool tree that the scorer reads and writes.
        ws.DATA_DIR = tmp / "data"
        ec.EVAL_TOOL_ROOT = ws.DATA_DIR / "eval"
        ec.PREDICTION_OUTPUTS = ec.EVAL_TOOL_ROOT / "prediction_outputs"
        pe.PREDICT_INPUTS = ws.DATA_DIR / "eval-inputs" / "predict"
        je.JUDGE_CACHE = ws.DATA_DIR / "eval-inputs" / "judge"
        guidelines_dir = tmp / "guidelines"
        guidelines_dir.mkdir()
        prompt_checks.stand_in_guidelines(guidelines_dir)
        for task in ec.TASKS:
            client_checks.stage(task, POPULATION)

        check_layout(tmp, guidelines_dir)
        check_other_cases(tmp, guidelines_dir)
        check_full_record(tmp, guidelines_dir)
        check_joint(tmp, guidelines_dir)
        if os.environ.get("PRAGMATA_EVAL_SRC"):
            check_scoring(tmp)
        else:
            print(
                "SKIPPED  scoring proof: PRAGMATA_EVAL_SRC is unset, so `pragmata eval "
                "score` cannot run. Set it to the eval pin's src/ to run this part."
            )
    server.shutdown()
    print("all judge output checks passed (against the local mock only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
