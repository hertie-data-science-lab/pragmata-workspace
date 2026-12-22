"""File a finished LLM-judge run where `pragmata eval score --prediction-id` reads it.

The judge's output is scored by the same path as the fine-tuned evaluators', so it takes the
same shape on disk. Read off the eval pin, that path resolves a prediction run as follows
(core/paths/eval_paths.py `resolve_eval_score_input`, core/eval/imports.py
`import_eval_score_frame`):

- `data/eval/prediction_outputs/<id>/pragmata_predict.meta.json` must exist and validate as
  `EvalPredictMeta` - `run_id`, `created_at`, `task`, `unlabeled_data_path`, nothing else -
  and its `task` must be the one being scored. The directory NAME is the id; `run_id`
  inside is not compared with it.
- `predictions.csv` beside it is read, tlmtc's generic `text`/`text_pair` columns are
  renamed back to the task's own, and the frame must satisfy the score schema: both text
  columns non-blank, every one of the task's labels as 0/1, `record_uuid`, and for
  retrieval `chunk_id` and `chunk_rank`. `n_retrieved_chunks` is what panel completeness
  is checked against.

So a judge run is one directory per task, `<judge_id>-<task>-<population>/`, holding those
two files plus:

- `probabilities.csv` - the same rows with P(yes) per label, as tlmtc writes one. Present
  only where the endpoint returned token logprobs; never filled from anything else.
- `failures.csv` - one row per item that got no usable answer. Those items are absent from
  `predictions.csv`, because the score schema admits no blank label and a guessed one would
  be a fabricated measurement. Always written, so "no failures" is a statement too.
- `predict_provenance.workspace.json` - the workspace record the scorer discovers runs by.

`data/eval/` is pragmata's tree by the ownership rule in docs/report-deliverables.md. These
directories are the deliberate exception: they are laid out as pragmata's own so that its
scorer reads them, and the workspace record inside says who wrote them.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))

import eval_common as ec
import judge_client as jc
import judge_prompt as jp
import workspace as ws

FAILURE_COLUMNS = ("error_kind", "error", "requests", "raw")


def file_run(run: SimpleNamespace, results: list[dict], summary: dict) -> Path:
    """Write a completed run's prediction directory; return it.

    The directory is rebuilt whole from the run's cached results and swapped into place, so
    it never mixes two states of a run - a re-run that answers a previously failed item
    replaces the earlier filing rather than patching it.
    """
    task = run.task
    labels = list(ec.LABELS[task])
    answered = [i for i, r in enumerate(results) if r["status"] == "ok"]
    failed = [i for i, r in enumerate(results) if r["status"] != "ok"]
    if not answered:
        raise SystemExit(
            f"{run.prediction_id}: not one of {len(results)} item(s) was answered, so "
            "there is nothing to file. The failures are in the run's cache."
        )

    final_dir = ec.PREDICTION_OUTPUTS / run.prediction_id
    building = final_dir.with_name(final_dir.name + ".building")
    if building.exists():
        shutil.rmtree(building)
    building.mkdir(parents=True)

    # tlmtc's shape: the staged columns with the two text columns under their generic
    # names, then one column per label.
    text, text_pair = ec.TEXT_COLUMNS[task]
    # The full-record variant's supporting field was shown to the judge but is not a
    # column of the staged population, so it is not filed as one.
    shown_only = ["item", *([run.supporting.field] if run.supporting else [])]
    staged = run.frame.drop(columns=shown_only).rename(
        columns={text: "text", text_pair: "text_pair"}
    )
    predictions = staged.iloc[answered].copy()
    for label in labels:
        predictions[label] = [results[i]["labels"][label] for i in answered]
    predictions.to_csv(building / "predictions.csv", index=False, encoding="utf-8")

    written = ["predictions.csv", "failures.csv", "pragmata_predict.meta.json"]
    if any(results[i]["logprobs_returned"] for i in answered):
        probabilities = staged.iloc[answered].copy()
        for label in labels:
            # None stays a blank cell: an answer whose logprobs were missing or unreadable.
            probabilities[label] = [
                (results[i]["p_yes"] or {}).get(label) for i in answered
            ]
        probabilities.to_csv(
            building / "probabilities.csv", index=False, encoding="utf-8"
        )
        written.insert(1, "probabilities.csv")

    identity = [c for c in staged.columns if c not in ("text", "text_pair")]
    failures = staged.iloc[failed][identity].copy()
    for column in FAILURE_COLUMNS:
        failures[column] = [results[i].get(column, "") for i in failed]
    failures.to_csv(building / "failures.csv", index=False, encoding="utf-8")

    (building / "pragmata_predict.meta.json").write_text(
        json.dumps(
            {
                "run_id": f"{run.judge_id}-{task}",
                "created_at": datetime.now(UTC).isoformat(),
                "task": task,
                "unlabeled_data_path": str(run.csv_path),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    config = run.config
    guidelines = list(run.guidelines.values())
    record = ws.provenance(
        script="scripts/eval/judge_evaluators.py",
        inputs=[
            run.csv_path,
            *(document.path for document in guidelines),
            jp.SCAFFOLD,
            *((jp.FEW_SHOT_IDS,) if config.few_shot else ()),
            *((run.supporting.csv_path,) if run.supporting else ()),
        ],
        task=task,
        population=run.population,
        predictor="llm_judge",
        judge_id=run.judge_id,
        # The name the scorer's identity column reads; for a judge it is the judge id.
        evaluator_run_id=run.judge_id,
        prediction_id=run.prediction_id,
        prediction_dir=jp.shown(final_dir),
        input_csv=jp.shown(run.csv_path),
        input_csv_sha256=run.sidecar["output_sha256"],
        input_provenance={
            key: run.sidecar.get(key)
            for key in (
                "freeze_date",
                "corpus_sources",
                "n_records_valid",
                "n_records_rejected",
                "grain",
                "n_rows",
            )
            if run.sidecar.get(key) is not None
        },
        judge_config={
            "name": config.name,
            "variants": config.variants,
            "sha256": config.sha256,
            "files": config.files,
            "values": config.values,
        },
        model_requested=config.model,
        # As the endpoint named itself in its replies - for an undated hosted alias this,
        # with generated_at, is the only record of which model answered.
        models_returned=summary["models_returned"],
        prompt={
            "scaffold_sha256": ws.sha256_file(jp.SCAFFOLD),
            "system_prompt_sha256": run.system_prompt_sha256,
            "response_schema_sha256": run.response_schema_sha256,
            "extractor_version": jc.EXTRACTOR_VERSION,
            # What each item was asked: one request per label, or "all" in one (joint).
            "asks": [ask.name for ask in run.asks],
            "ui_catalogue_pragmata_sha": run.ui.pragmata_sha,
            "ui_catalogue_de_sha256": run.ui.locale_sha256,
        },
        guidelines=[
            {"path": jp.shown(document.path), "sha256": document.sha256}
            for document in guidelines
        ],
        few_shot={
            "ids_sha256": ws.sha256_file(jp.FEW_SHOT_IDS) if config.few_shot else None,
            "items": ["|".join(example["key"]) for example in run.examples],
        },
        # Full record only: which staged corpus CSV the supporting field was joined from.
        supporting=(
            {
                "field": run.supporting.field,
                "csv": jp.shown(run.supporting.csv_path),
                "sha256": run.supporting.sha256,
                "corpus_sources": run.supporting.corpus_sources,
            }
            if run.supporting
            else None
        ),
        counts=summary,
        # Which of the cases applied: token_logprobs, token_logprobs_partial,
        # absent_endpoint_returned_no_logprobs, or not_requested.
        probabilities=summary["probabilities"],
        evaluator_label_names=labels,
        files=written,
    )
    (building / "predict_provenance.workspace.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if final_dir.exists():
        shutil.rmtree(final_dir)
    building.rename(final_dir)
    return final_dir
