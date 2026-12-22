#!/usr/bin/env python3
"""Label a staged population with an LLM judge - the baseline beside the fine-tuned evaluators.

The judge labels the same items the fine-tuned evaluators predict on, from the same staged
CSVs (`make eval-predict-inputs`), prompted with the guidelines the human annotators were
given. One request per item returns all of the task's labels. See
[Synthetic evaluators](../../docs/synthetic-evaluators.md).

Which judge, and which variant of it, is committed configuration under
`configs/eval/judge/`: one YAML per judge over a shared reference, plus named variants.
Endpoints and keys come from the environment variables the judge's file names.

A completed run is filed as `data/eval/prediction_outputs/<judge_id>-<task>-<population>/`
in the layout `pragmata eval score --prediction-id` reads (judge_output.py), so
`score_synthetic_predictions.py --judge <judge_id>` scores it like an evaluator's.

`--dry-run` renders every prompt and prints an item count and an approximate token total
without calling anything; `--limit N` judges the first N items only, as a smoke test, and
files nothing.

Usage:
  scripts/eval/judge_evaluators.py retrieval --population annotated --judge open-mid --dry-run
  scripts/eval/judge_evaluators.py retrieval --population annotated --judge open-mid --limit 5
  scripts/eval/judge_evaluators.py retrieval --population annotated --judge open-mid
  scripts/eval/judge_evaluators.py retrieval --population annotated --judge open-mid --variant few-shot
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import httpx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))

import eval_common as ec
import judge_client as jc
import judge_output as jo
import judge_prompt as jp
import predict_evaluators as pe
import workspace as ws

# Per-item results of each judge run, so an interrupted run continues and a re-run does not
# pay again. Under data/eval-inputs/ rather than data/eval/: that tree is pragmata's and
# holds finished prediction runs, which this is not yet.
JUDGE_CACHE = ws.DATA_DIR / "eval-inputs" / "judge"

# Where the full-record variant reads each task's supporting field from: the staged corpus
# CSV of another task, and its column. See supporting_fields.
SUPPORTING_SOURCE = {
    "retrieval": ("generation", "answer"),
    "grounding": ("generation", "query"),
    "generation": ("grounding", "context_set"),
}

# A run stops once this many items in a row have exhausted their retries on the transport:
# the endpoint is down, and working through the rest would only spend the backoff on each.
MAX_CONSECUTIVE_TRANSPORT_FAILURES = 10
PROGRESS_EVERY = 50


def supporting_fields(task: str) -> SimpleNamespace:
    """Each record's supporting field for a task, by record_uuid, for the full-record variant.

    The annotators could open one further field per task - the generated answer beside a
    chunk, the query beside an answer and its context, the context set beside a query and
    its answer. The annotation export does not carry them, and neither does a task's own
    staged CSV. The staged `corpus` population does, one task over: it is built from the
    curated records, which hold query, answer and context set together, under the
    `record_uuid` pragmata derives from exactly those contents. So the join needs no
    staging of its own, and a matching `record_uuid` is itself the evidence that the field
    belongs to the item. The source CSV goes through the same guard as any staged input.
    """
    source_task, column = SUPPORTING_SOURCE[task]
    csv_path, sidecar = pe.staged_csv(source_task, "corpus")
    frame = pd.read_csv(
        csv_path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8",
        usecols=["record_uuid", column],
    )
    return SimpleNamespace(
        field=jp.SUPPORTING_FIELD[task],
        by_record=dict(zip(frame["record_uuid"], frame[column])),
        csv_path=csv_path,
        sha256=sidecar["output_sha256"],
        corpus_sources=sidecar.get("corpus_sources"),
    )


def prepare(
    task: str,
    population: str,
    config: SimpleNamespace,
    *,
    guidelines_dir: Path,
    exports: Path,
) -> SimpleNamespace:
    """Everything a run is made of, before any request: the items and what each is told.

    The staged CSV goes through the same guard `eval-predict` applies - sidecar present,
    population and freeze pin matching, bytes unchanged since staging - so the judge cannot
    label a population the fine-tuned evaluators' numbers do not describe.
    """
    csv_path, sidecar = pe.staged_csv(task, population)
    # Read as text, blanks kept as blanks: the identity columns are written back out
    # beside the labels, and a chunk whose text is the string "NA" is still a chunk.
    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8")
    if "source_domain" not in frame.columns:
        raise SystemExit(
            f"{jp.shown(csv_path)} has no source_domain column, so the item's programme "
            "area - which the annotators knew - cannot be stated."
        )
    supporting = supporting_fields(task) if config.full_record else None
    if supporting:
        absent = ~frame["record_uuid"].isin(supporting.by_record)
        if absent.any():
            raise SystemExit(
                f"full record: {int(absent.sum())} of {len(frame)} {task} item(s) in "
                f"{jp.shown(csv_path)} have no record in {jp.shown(supporting.csv_path)}, "
                "so their supporting field is unknown.\n  The judge does not label part "
                "of a population under a variant's name. Check that the corpus "
                "population was staged from the curated corpus these items came from."
            )
        frame[supporting.field] = frame["record_uuid"].map(supporting.by_record)

    ui = jp.ui_catalog()
    scaffold = jp.load_scaffold()
    guidelines = jp.load_guidelines(guidelines_dir)
    programmes = jp.programme_names()

    examples = []
    if config.few_shot:
        examples = jp.few_shot_examples(task, ec.resolve_exports(exports))
        for example in examples if supporting else ():
            record_uuid = example["key"][0]
            if record_uuid not in supporting.by_record:
                raise SystemExit(
                    f"full record: few-shot item {'/'.join(example['key'])} has no "
                    f"record in {jp.shown(supporting.csv_path)}."
                )
            example["row"][supporting.field] = supporting.by_record[record_uuid]
    system = jp.system_prompt(
        task, config, ui, scaffold, guidelines, programmes, examples=examples
    )
    schema = jp.response_schema(task, ui, reasoning=config.reasoning)

    # An item shown to the judge as an example is never judged, and so never scored.
    shown_as_example = {"|".join(example["key"]) for example in examples}
    keys = list(ec.ITEM_KEYS[task])
    frame["item"] = frame[keys].agg("|".join, axis=1)
    if frame["item"].duplicated().any():
        raise SystemExit(
            f"{jp.shown(csv_path)} holds duplicate items; staging writes one row per item."
        )
    judged = frame[~frame["item"].isin(shown_as_example)].reset_index(drop=True)
    messages = [
        jp.render_item(
            task, row, ui, scaffold, programmes, full_record=config.full_record
        )
        for row in judged.to_dict("records")
    ]
    return SimpleNamespace(
        task=task,
        population=population,
        config=config,
        judge_id=jp.judge_id(config),
        prediction_id=f"{jp.judge_id(config)}-{task}-{population}",
        csv_path=csv_path,
        sidecar=sidecar,
        supporting=supporting,
        frame=judged,
        n_staged=len(frame),
        n_examples_excluded=len(frame) - len(judged),
        ui=ui,
        guidelines=guidelines,
        examples=examples,
        system=system,
        schema=schema,
        messages=messages,
    )


def dry_run(run: SimpleNamespace) -> None:
    """Print the first item's full prompt (stdout) and the run's totals (stderr)."""
    count, how = jc.token_counter()
    system_tokens = count(run.system)
    item_tokens = [count(message) for message in run.messages]
    prompt_tokens = system_tokens * len(item_tokens) + sum(item_tokens)
    if run.messages:
        print("=== SYSTEM ===")
        print(run.system)
        print("\n=== USER (first item) ===")
        print(run.messages[0])
    print(
        f"dry run: {run.prediction_id}\n"
        f"  items to judge:        {len(run.messages)}"
        f" ({run.n_examples_excluded} excluded as few-shot examples)\n"
        f"  system prompt tokens:  {system_tokens} (sent with every item)\n"
        f"  largest item tokens:   {max(item_tokens, default=0)}\n"
        f"  prompt tokens, total:  {prompt_tokens}\n"
        f"  completion tokens:     at most {run.config.max_tokens} per item, "
        f"{(run.config.max_tokens or 0) * len(item_tokens)} in total\n"
        f"  token counts are approximate ({how}); nothing was sent anywhere.",
        file=sys.stderr,
    )


def execute(
    run: SimpleNamespace, *, limit: int | None, overwrite: bool
) -> list[dict | None]:
    """Judge every item not already answered in the cache; return one result per item.

    Bounded concurrency over one HTTP client. Each result is written to the cache the
    moment it arrives, so an interrupt - or the consecutive-failure stop below - loses only
    the requests in flight. The returned list is in the staged CSV's order; an entry is
    None only for an item beyond `limit`.
    """
    config = run.config
    if config.model.startswith(jp.PLACEHOLDER_PREFIX):
        raise SystemExit(
            f"judge {config.name!r} still has a placeholder model id ({config.model}).\n"
            f"  Confirm the model and set it in configs/eval/judge/{config.name}.yaml."
        )
    url, headers = jc.endpoint(config)
    labels = ec.LABELS[run.task]
    cache = jc.ItemCache(
        JUDGE_CACHE / run.prediction_id,
        {
            "prediction_id": run.prediction_id,
            "config_sha256": config.sha256,
            "system_prompt_sha256": jp.sha256_text(run.system),
            "response_schema_sha256": jp.sha256_text(
                json.dumps(run.schema, sort_keys=True)
            ),
            "input_csv_sha256": run.sidecar["output_sha256"],
        },
        overwrite=overwrite,
    )

    items = list(run.frame["item"])[:limit]
    shas = [jp.sha256_text(message) for message in run.messages[:limit]]
    pending = [
        index
        for index, (item, sha) in enumerate(zip(items, shas))
        if cache.answered(item, sha) is None
    ]
    print(
        f"judging {run.prediction_id}: {len(items)} item(s), {len(items) - len(pending)} "
        f"already answered in {jp.shown(cache.directory)}, {len(pending)} to ask "
        f"(model {config.model}, concurrency {config.concurrency})",
        file=sys.stderr,
    )

    consecutive_transport = 0
    with (
        httpx.Client() as client,
        ThreadPoolExecutor(max_workers=config.concurrency) as pool,
    ):
        futures = {
            pool.submit(
                jc.judge_item,
                client,
                url,
                headers,
                config,
                jc.request_payload(config, run.system, run.messages[index], run.schema),
                labels,
                run.ui,
            ): index
            for index in pending
        }
        try:
            for done, future in enumerate(as_completed(futures), start=1):
                index = futures[future]
                record = cache.add(items[index], shas[index], future.result())
                transport = record.get("error_kind") == "transport"
                consecutive_transport = consecutive_transport + 1 if transport else 0
                if consecutive_transport >= MAX_CONSECUTIVE_TRANSPORT_FAILURES:
                    raise SystemExit(
                        f"{consecutive_transport} items in a row could not reach the "
                        f"endpoint (last: {record.get('error')}).\n"
                        "  Stopping; what was answered is cached, so re-running continues "
                        "from here."
                    )
                if done % PROGRESS_EVERY == 0:
                    print(f"  {done}/{len(pending)} asked", file=sys.stderr)
        except (KeyboardInterrupt, SystemExit):
            pool.shutdown(wait=False, cancel_futures=True)
            raise

    results: list[dict | None] = [cache.result(item) for item in items]
    return results + [None] * (len(run.frame) - len(items))


def summarise(run: SimpleNamespace, results: list[dict | None]) -> dict:
    """Counts of what a run produced, and which of the three probability cases applied."""
    judged = [r for r in results if r is not None]
    answered = [r for r in judged if r["status"] == "ok"]
    failures = Counter(
        r.get("error_kind", "unknown") for r in judged if r["status"] != "ok"
    )
    with_logprobs = sum(1 for r in answered if r["logprobs_returned"])
    if not run.config.logprobs:
        probabilities = "not_requested"
    elif not with_logprobs:
        probabilities = "absent_endpoint_returned_no_logprobs"
    elif with_logprobs < len(answered):
        probabilities = "token_logprobs_partial"
    else:
        probabilities = "token_logprobs"
    # At temperature 0 the chosen answer is the likeliest token, so P(yes) and the label
    # should agree except where one answer's mass is split across several spellings. A count
    # far from zero says the answer-token position is being misread - the first thing to
    # look at on a live run.
    disagreements = sum(
        1
        for r in answered
        for label, p_yes in (r.get("p_yes") or {}).items()
        if p_yes is not None and (p_yes >= 0.5) != bool(r["labels"][label])
    )
    unreadable = sum(
        1
        for r in answered
        for p_yes in (r.get("p_yes") or {}).values()
        if p_yes is None
    )
    return {
        "n_staged": run.n_staged,
        "n_few_shot_excluded": run.n_examples_excluded,
        "n_judged": len(judged),
        "n_answered": len(answered),
        "n_failed": sum(failures.values()),
        "failures_by_kind": dict(failures),
        "probabilities": probabilities,
        "n_answers_with_logprobs": with_logprobs,
        "n_label_probabilities_unreadable": unreadable,
        "n_probability_label_disagreements": disagreements,
        "models_returned": sorted(
            {r["model_returned"] for r in judged if r.get("model_returned")}
        ),
        "prompt_tokens": sum(
            (r.get("usage") or {}).get("prompt_tokens", 0) for r in judged
        ),
        "completion_tokens": sum(
            (r.get("usage") or {}).get("completion_tokens", 0) for r in judged
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("task", choices=list(ec.TASKS))
    parser.add_argument(
        "--population", choices=list(pe.STAGED_POPULATIONS), required=True
    )
    parser.add_argument(
        "--judge",
        required=True,
        help="A judge under configs/eval/judge/ by name, or a path to a judge YAML.",
    )
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        help="A named variant from configs/eval/judge/_variants.yaml. Repeatable.",
    )
    parser.add_argument(
        "--guidelines-dir",
        type=Path,
        default=jp.GUIDELINES_DIR,
        help="Where the two annotator documents are (default: docs/annotation-guidelines/).",
    )
    parser.add_argument(
        "--exports",
        type=Path,
        default=ec.FROZEN_EXPORTS,
        help=(
            "Annotation export tree the few-shot variant reads its examples from "
            "(default: the frozen canonical export)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Render the prompts and print item and approximate token totals; call nothing.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="Smoke test: judge only the first N items and print their answers.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Discard this run's cached results and start again.",
    )
    args = parser.parse_args()

    config = jp.load_judge_config(args.judge, args.variant)
    run = prepare(
        args.task,
        args.population,
        config,
        guidelines_dir=args.guidelines_dir,
        exports=args.exports,
    )
    if args.dry_run:
        dry_run(run)
        return 0

    results = execute(run, limit=args.limit, overwrite=args.overwrite)
    summary = summarise(run, results)
    print(json.dumps(summary, indent=2), file=sys.stderr)
    if args.limit is not None:
        for result in results[: args.limit]:
            shown = {
                k: result.get(k) for k in ("item", "status", "labels", "p_yes", "error")
            }
            print(json.dumps(shown, ensure_ascii=False))
        print(
            f"smoke test only: {summary['n_judged']} of {len(run.frame)} item(s) judged, "
            "nothing filed.",
            file=sys.stderr,
        )
        return 0

    final_dir = jo.file_run(run, results, summary)
    if summary["n_failed"]:
        print(
            f"note: {summary['n_failed']} item(s) got no usable answer "
            f"({summary['failures_by_kind']}). They are listed in failures.csv and absent "
            "from predictions.csv;\n  re-running asks for them again.",
            file=sys.stderr,
        )
    print(f"SUCCESS: {final_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
