#!/usr/bin/env python3
"""Train the synthetic evaluators - the recommended config per task, plus its diagnostics.

The workspace side of `pragmata eval train-evaluator`. Stages the pooled per-task training
CSVs out of the frozen canonical export, then trains one evaluator per task at the
configuration each task's numbers were established under. Runs on the GPU box: the training
extra is not in this workspace's lock, see [Synthetic evaluators](../../docs/synthetic-evaluators.md).

The per-task configuration lives in configs/eval/training/ - a shared `_common.yaml`
deep-merged with one file per task, mirroring configs/annotation/querygen_specs/. Those values
are pins behind published numbers, so they are committed data rather than code, and each one
is documented beside itself, including the levers tested and found not to help.

Usage:
  scripts/eval/train_evaluators.py combine                 # -> data/eval-inputs/training/
  scripts/eval/train_evaluators.py check-sequence-length   # diagnostic, trains nothing
  scripts/eval/train_evaluators.py train <task>            # retrieval: [--threshold-type ...]
  scripts/eval/train_evaluators.py combine --fold 0        # one cross-fitting fold's inputs
  scripts/eval/train_evaluators.py train <task> --fold 0   # ...and its run, <task>-rep0-fold0-...
  scripts/eval/train_evaluators.py train <task> --fold 0 --rep 1   # another repetition's

Long training runs belong under nohup; grounding takes 2+ hours. See the doc.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))

import eval_common as ec
import workspace as ws

# Staged pooled CSVs handed to train_evaluator, alongside the scoring stage's own staging
# root. Under data/eval-inputs/ and not data/eval/ for the reason score_human_annotations.py
# gives: data/eval/ is pragmata's tool tree and holds only what pragmata wrote there. The
# `training/` leaf keeps these apart from the scorer's per-policy dirs - the two are pooled
# under different filters and must not collide.
TRAINING_INPUTS = ws.DATA_DIR / "eval-inputs" / "training"

# The Hugging Face cache, mirroring the Makefile's own `HF_HOME ?= $(CURDIR)/.hf` so a direct
# run of this script lands where a `make` run does. Not merely tidiness: on this shared box
# ~/.cache/huggingface was created root-owned mode 755, so the fallback cannot be written and
# the tokenizer download fails outright. In-tree it inherits the checkout's default ACL and the
# base model is fetched once for everyone. Set here rather than left to the Makefile because
# every other machine-dependent path in this pipeline resolves from the script's own location
# too - that is what makes `make` and a direct invocation behave identically. setdefault, not
# assignment, so an operator's own HF_HOME still wins, exactly as the Makefile's `?=` does; and
# at import time, because transformers reads it when IT is imported, inside the functions below.
os.environ.setdefault("HF_HOME", str(ws.ROOT / ".hf"))

# Per-task training config, mirroring configs/annotation/querygen_specs/: a shared
# underscore-prefixed file deep-merged with one file per unit. The values are pins behind
# published numbers, so they are committed data rather than code - the same reasoning that
# puts the freeze pin in configs/eval/freeze.conf.
TRAINING_CONFIGS = ws.ROOT / "configs" / "eval" / "training"
COMMON_CONFIG = TRAINING_CONFIGS / "_common.yaml"

SEQUENCE_LIMITS = (1024, 1536, 2048, 3072, 4096, 6144, 8192)


def _task_config(task: str) -> dict:
    """_common.yaml deep-merged with <task>.yaml, task values winning.

    Merged with pragmata's own deep_merge, so the result is identical to what its layered
    config resolution would produce - the same reasoning as scripts/annotation/merge_yaml.py,
    which composes querygen's _runtime.yaml with each spec. Merged here rather than written to
    a temp file and passed as config_path, because the caller has to supply base_dir and
    labeled_data_path as overrides anyway and train_evaluator deep-merges overrides too.
    """
    import yaml
    from pragmata.core.settings.settings_base import deep_merge

    task_config = TRAINING_CONFIGS / f"{task}.yaml"
    merged: dict = {}
    for path in (COMMON_CONFIG, task_config):
        if not path.exists():
            raise SystemExit(
                f"missing training config {path.relative_to(ws.ROOT)}.\n"
                "  Each task needs one, deep-merged over _common.yaml. Restore it from git."
            )
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise SystemExit(f"{path}: YAML root must be a mapping")
        merged = deep_merge(merged, data)

    declared = merged.pop("task", None)
    if declared is not None and declared != task:
        raise SystemExit(
            f"{task_config.relative_to(ws.ROOT)} declares task: {declared}, "
            f"but was loaded for {task}."
        )
    return merged


def _train(eval_api, **kwargs):
    """Call train_evaluator, turning a missing training extra into an instruction.

    tlmtc is imported lazily inside pragmata's own adapter, not at api.eval import time, so
    the absence of the training stack only surfaces here - as a bare ImportError several
    frames deep, which reads as a bug rather than as an unconfigured environment.
    """
    try:
        return eval_api.train_evaluator(**kwargs)
    except ImportError as exc:
        raise SystemExit(
            f"evaluator training needs a dependency this environment lacks: {exc}\n"
            "  The `eval` extra (pragmata[eval] -> tlmtc[train]) is deliberately NOT in this\n"
            "  workspace's uv.lock - it pulls a CUDA torch build, and the lock freezes the\n"
            "  environment behind the published human-label numbers.\n"
            "  Training runs on the GPU host against its own environment; the install steps\n"
            "  are in docs/synthetic-evaluators.md."
        ) from exc


def _narrow_labels(task: str) -> tuple[str, ...] | None:
    """Restrict a task to its trained labels, ec.TRAINED_LABELS. None where that is all of them.

    Reassigns pragmata's LABEL_COLUMNS_BY_TASK, which reaches only the code that re-reads it
    at CALL time: core/eval/transforms.py, where the label set decides what gets consolidated
    by majority and which columns become tlmtc's `label_*`. It does NOT reach the input
    contract. Each task's train schema is built from the same mapping at module IMPORT time in
    core/schemas/eval_input.py, so it has already frozen every label; the read still rejects
    a CSV missing one that is not trained. The staged CSV carries every export column, so
    that costs nothing here - but it means a label is dropped from training, not from the
    input.

    Shared by `train` and `check-sequence-length` so the diagnostic consolidates over the same
    label set the run will, rather than over all of them. Callers must have gone through
    ec.pragmata_eval() first, so that the import below resolves the same pragmata the run uses.
    """
    trained = ec.TRAINED_LABELS[task]
    if trained == ec.LABELS[task]:
        return None
    from pragmata.core.schemas import eval_input
    from pragmata.core.schemas.annotation_task import Task

    eval_input.LABEL_COLUMNS_BY_TASK[Task(task)] = trained
    print(f"{task} labels narrowed to: {', '.join(trained)}", file=sys.stderr)
    return trained


def fold_run(
    task: str, rep: int, fold: int, seed: int, config: dict | None = None
) -> SimpleNamespace:
    """One fold run's identity and the configuration it trains at: run_id, seed,
    config_sha256, config.

    Shared by `train`, which makes the run, and predict_evaluators, which has to find it
    again - both derive the id from the committed configuration, so "the fold 2 run" means
    the one trained at the pin, on this repetition of the folds and at this seed, never
    whichever is newest.

    ``seed`` is the caller's to resolve: a fold run trains at its repetition's seed -
    the assignment's `rep_seeds[r]`, which its staged inputs carry as `rep_seed`, and not
    whatever seed the repetition ended up dealt at - unless another is asked for. Whatever it is, it is written to every place tlmtc 0.4.2 and the
    Trainer under it read one:

    - `random_seed` - tlmtc's own, which reaches only its train/validation splitter
      (data_preparation.df_split, `random_state=random_seed + attempt`);
    - `trainer_args.seed` - Hugging Face `TrainingArguments.seed`. tlmtc builds every
      model through `model_init`, and the Trainer re-seeds with this value immediately
      before each call to it, so it sets the initialisation of the classification head
      (and of LoRA, were it on), and after that dropout and every other draw from the
      global generators;
    - `trainer_args.data_seed` - the generator behind the training sampler, i.e. the order
      of the batches.

    tlmtc leaves the last two at the Trainer's default of 42 whatever `random_seed` says,
    so without this a "second seed" would re-cut the validation split and then train the
    same initialisation in the same order. What no seed reaches from here: the Optuna
    sampler behind `hyperparameter_tuning` (retrieval), which tlmtc creates unseeded, and
    GPU non-determinism, since `full_determinism` stays off.
    """
    ec.pragmata_eval()
    config = copy.deepcopy(config) if config is not None else _task_config(task)
    kwargs = config.setdefault("train_kwargs", {})
    kwargs["random_seed"] = seed
    kwargs["trainer_args"] = {
        **kwargs.get("trainer_args", {}),
        "seed": seed,
        "data_seed": seed,
    }
    config_sha256 = ec.training_config_sha256(config, list(ec.TRAINED_LABELS[task]))
    return SimpleNamespace(
        run_id=ec.fold_run_id(task, rep, fold, seed, config_sha256),
        seed=seed,
        config_sha256=config_sha256,
        config=config,
    )


def _training_csv(
    task: str,
    fold: int | None = None,
    allow_noncanonical: bool = False,
    rep: int = 0,
) -> tuple[Path, dict]:
    """The staged pooled CSV for a task and its provenance sidecar, checked against the pin.

    Existence is not enough, and that gap is a silent one: `combine` pools whatever freeze the
    pin named when it ran, and nothing downstream re-reads the CSV's origin afterwards.
    ec.require_fresh_staged_csv owns that rule and its reasoning; this names the layout and
    the target that rebuilds it. The freeze check is unconditional, because every training
    input is pooled from the frozen export - a moved pin always makes this CSV the previous
    dataset.

    Applied to the diagnostic as well as to training: `check-sequence-length` exists to say
    what the next run will tokenise, and a stale CSV makes that answer wrong in the same way.

    With ``fold`` it is the training remainder of that fold of repetition ``rep``, under
    `rep<r>-fold<k>/`, and the assignment that cut it is checked as well - see
    ec.require_current_folds.
    """
    if fold is None:
        path = TRAINING_INPUTS / f"{task}.csv"
        rebuild = (
            "  Run `make eval-train-inputs` - it pools the frozen export per task."
        )
    else:
        path = _fold_dir(rep, fold) / f"{task}.csv"
        rebuild = _fold_rebuild(rep, fold)
    sidecar = ec.require_fresh_staged_csv(
        path,
        rebuild=rebuild,
        check_freeze=True,
        allow_noncanonical=allow_noncanonical,
    )
    if fold is not None:
        ec.require_current_folds(sidecar, path, rep, fold, rebuild)
    return path, sidecar


def _fold_dir(rep: int, fold: int) -> Path:
    """Where one fold of one repetition is staged. Both are in the name, so the folds of
    different repetitions lie side by side and never over one another."""
    return TRAINING_INPUTS / f"rep{rep}-fold{fold}"


def _fold_rebuild(rep: int, fold: int) -> str:
    return (
        f"  Run `make eval-train-inputs FOLD={fold} REP={rep}` - it cuts the pooled "
        "export by fold."
    )


def _heldout_csv(
    task: str,
    fold: int,
    training_sidecar: dict,
    allow_noncanonical: bool = False,
    rep: int = 0,
) -> tuple[Path, dict]:
    """A fold's held-out file, checked as its training remainder is and against it.

    The two files are one cut of one export, so beyond each being fresh they have to name
    the same assignment: a held-out file left over from an earlier staging would otherwise
    test a model on rows it has just trained on.
    """
    path = _fold_dir(rep, fold) / f"{task}.heldout.csv"
    rebuild = _fold_rebuild(rep, fold)
    sidecar = ec.require_fresh_staged_csv(
        path,
        rebuild=rebuild,
        check_freeze=True,
        allow_noncanonical=allow_noncanonical,
    )
    ec.require_current_folds(sidecar, path, rep, fold, rebuild)
    if sidecar.get("folds_sha256") != training_sidecar.get("folds_sha256"):
        raise SystemExit(
            f"{path.relative_to(ws.ROOT)} and the training CSV beside it were cut by "
            f"different fold assignments.\n{rebuild}"
        )
    return path, sidecar


def combine(exports: Path) -> int:
    """Pool the frozen per-programme export CSVs into one training CSV per task.

    Programmes come from the export tree rather than a hardcoded list, via
    ec.programmes(), which also drops EXCLUDED_PROGRAMMES and checks the freeze pin is not
    stale. That matters here beyond tidiness: an earlier version of this pipeline carried a
    hardcoded list naming `monitor`, which was never a domain - it was a throwaway export
    directory log.py used to write, picked up by anything globbing exports/*/ and silently
    double-counting the last domain in the loop with stale values (fixed upstream in
    09e2a9a). Deriving the list removes the possibility.

    Rows are filtered to submitted responses. Exports run with include_discarded=true and a
    discarded response is an abstention carrying no labels, so pooling raw rows trains on
    null labels.

    `source_domain` is always written, never trusted from the input: it is not an export
    column at all, and a stray pre-existing value would mis-attribute rows in any per-domain
    breakdown of the results.

    Pools every task before writing any of them. Both failure modes here are mid-loop -
    ec.read_task raises on a schema change, and a task nobody annotated raises below - so
    writing inside the pooling loop would leave data/eval-inputs/training/ half rewritten from
    this export and half left over from the last one. A mixed-vintage staging directory is
    worse than no output at all, because the freshness guard on the other side checks each CSV
    against the pin independently and all three would still pass.

    The sidecar's freeze stamp is ec.export_stamp: the pinned date for the pinned freeze
    and null for any other tree, which `train` then refuses unless told otherwise.
    """
    programmes = ec.programmes(exports)
    stamp = ec.export_stamp(exports)
    print(f"pooling {len(programmes)} programme(s) from {exports}", file=sys.stderr)

    pooled_by_task: dict[str, pd.DataFrame] = {}
    contributors_by_task: dict[str, list[str]] = {}
    for task in ec.TASKS:
        frames = []
        contributing = []
        for programme in programmes:
            raw = ec.read_task(exports, programme, task)
            frame = ec.submitted(raw)
            if frame.empty:
                reason = "no_data" if raw.empty else "no_rows_after_filter"
                print(
                    f"  {programme}/{task}: contributes nothing ({reason})",
                    file=sys.stderr,
                )
                continue
            frame = frame.copy()
            frame["source_domain"] = programme
            print(f"  {programme}/{task}: {len(frame)} rows", file=sys.stderr)
            frames.append(frame)
            contributing.append(programme)

        if not frames:
            raise SystemExit(
                f"no programme contributed any {task} rows from {exports}.\n"
                "  Nothing to train on - check the export tree is populated."
            )

        pooled_by_task[task] = pd.concat(frames, ignore_index=True)
        contributors_by_task[task] = contributing

    TRAINING_INPUTS.mkdir(parents=True, exist_ok=True)
    for task, pooled in pooled_by_task.items():
        target = TRAINING_INPUTS / f"{task}.csv"
        pooled.to_csv(target, index=False, encoding="utf-8")

        # A provenance sidecar even though these are staged inputs rather than deliverables:
        # a training run's own record names this CSV, so the CSV has to name the export rows
        # and the code that built it. output_sha256 is the CSV's own bytes rather than its
        # inputs', which is what lets `train` refuse a CSV that has drifted from the record
        # beside it - see _training_csv. contributing_programmes is narrower than programmes
        # for a related reason: `inputs` names every per-programme CSV that was looked for
        # (a missing one is recorded as such, not dropped), and an export that exists but
        # holds no submitted rows for this task is not distinguishable there at all - so
        # the programmes that actually supplied rows are listed separately.
        prov = ws.provenance(
            script="scripts/eval/train_evaluators.py",
            inputs=[exports / p / f"{task}.csv" for p in programmes],
            task=task,
            programmes=programmes,
            contributing_programmes=contributors_by_task[task],
            excluded_programmes=sorted(ec.EXCLUDED_PROGRAMMES),
            **stamp,
            row_filter="submitted",
            output_sha256=ws.sha256_file(target),
        )
        ec.sidecar_path(target).write_text(
            json.dumps(prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        print(
            f"wrote {target.relative_to(ws.ROOT)} "
            f"({len(pooled)} rows, {pooled['source_domain'].nunique()} domains)",
            file=sys.stderr,
        )
        # Label prevalence per task - grounding's two dropped labels are visible here. At
        # RESPONSE-ROW grain, which is not quite the grain that decides trainability:
        # consolidating to items is a pragmata transform, and this subcommand deliberately
        # imports nothing from pragmata, so check_sequence_length owns the item counts.
        for label in ec.LABELS[task]:
            counts = pooled[label].value_counts(dropna=False).to_dict()
            n_true = int(counts.get(True, 0))
            n_false = int(counts.get(False, 0))
            print(
                f"    {label}: {n_true} positive / {n_false} negative", file=sys.stderr
            )
        print(
            "    ^ response rows. Training consolidates each item's responses to one row by "
            "majority first;\n      `make eval-train-seqlen` prints the item counts, which "
            "are the actual data floor.",
            file=sys.stderr,
        )
    return 0


def _class_counts(
    frame: pd.DataFrame, label_columns: list[str]
) -> dict[str, list[int]]:
    """{label column: [negatives, positives]} of a tlmtc-shaped frame, at item grain."""
    return {
        column: [int((frame[column] == 0).sum()), int((frame[column] == 1).sum())]
        for column in label_columns
    }


def combine_fold(exports: Path, fold: int, folds_path: Path, rep: int = 0) -> int:
    """Stage one cross-fitting fold: per task, the training remainder and the held-out file.

    Cuts the same pool `combine` writes by one repetition of the committed fold assignment
    (build_folds.py) - repetition 0, the primary one, unless ``rep`` names another. The
    files go under `rep<r>-fold<k>/` and carry the repetition and its seed in their
    sidecars:

    - `<task>.csv` - every row whose query is NOT in fold k, in the export's own
      shape. This is `labeled_data_path`, so pragmata reads, validates and consolidates it
      exactly as it does the single-split CSV, and tlmtc cuts its validation split out of
      it. Grounding and generation gain a `split_group` column holding the query key, which
      makes that validation split query-grouped too: pragmata passes the column through for
      these two tasks and tlmtc groups on it. Retrieval cannot have one - pragmata derives
      its `split_group` from `record_uuid` and rejects an input column of that name - so
      its validation split stays grouped by record.
    - `<task>.heldout.csv` - fold k itself, in the shape tlmtc reads as
      `raw_test_csv`: `text`, `text_pair`, `split_group` and the `label_*` columns, one row
      per ITEM. tlmtc reads that file directly, without pragmata in between, so the
      consolidation pragmata would have applied is applied here, by pragmata's own
      `build_tlmtc_frame` and under the same label narrowing as the run. The
      item's identity columns are kept beside them; tlmtc ignores extra columns.

    Refuses before writing anything if a fold cannot be trained as tlmtc requires: every
    `label_*` column needs both classes in the training remainder AND in the held-out file,
    and no `split_group` may appear on both sides. `make eval-folds` checks the same thing
    before it writes an assignment, with a margin on the training side, so an assignment
    that was built does not get this far. All three tasks are checked before any is
    written, for the reason `combine` gives.

    After writing, each file is read back the way its consumer will read it and compared
    with what was staged, and only then given its sidecar - a file without one is refused
    by `train`, so a staging that fails here cannot be trained on.
    """
    pooled = ec.pool_submitted(exports)
    stamp = ec.export_stamp(exports)
    folds, assignment = ec.record_folds(folds_path, exports, pooled, stamp, rep)
    if fold not in range(assignment["k"]):
        raise SystemExit(
            f"--fold {fold} is outside this assignment's 0..{assignment['k'] - 1}."
        )

    # Task is pragmata's own enum; the binding keeps its class name deliberately.
    _eval_api, Task, _src_root = ec.pragmata_eval()
    from pragmata.core.eval.imports import import_eval_train_frame
    from pragmata.core.eval.transforms import build_tlmtc_frame
    from pragmata.core.schemas.eval_input import validate_eval_train_frame

    staged = {}
    problems = []
    for task in ec.TASKS:
        frame = pooled[task]
        if task != "retrieval":
            frame = frame.assign(
                split_group=frame["record_uuid"].map(folds["query_key"])
            )
        held_out = frame["record_uuid"].map(folds["fold"]) == fold
        _narrow_labels(task)
        shaped = {
            part: build_tlmtc_frame(
                validate_eval_train_frame(rows, task=Task(task)),
                task=Task(task),
                mode="train",
            )
            for part, rows in (
                ("training", frame[~held_out]),
                ("heldout", frame[held_out]),
            )
        }
        label_columns = [c for c in shaped["training"] if c.startswith("label_")]
        counts = {part: _class_counts(shaped[part], label_columns) for part in shaped}
        for part, per_label in counts.items():
            for column, (negatives, positives) in per_label.items():
                if not negatives or not positives:
                    problems.append(
                        f"{task}: {column} has {positives} positive / {negatives} "
                        f"negative item(s) in the {part} part"
                    )
        crossing = set(shaped["training"]["split_group"]) & set(
            shaped["heldout"]["split_group"]
        )
        if crossing:
            problems.append(f"{task}: {len(crossing)} split group(s) on both sides")
        # What survives the rename of the item's key columns: chunk_id for retrieval, whose
        # record_uuid became split_group, and record_uuid for the other two.
        identity = [c for c in ec.ITEM_KEYS[task] if c in shaped["heldout"]]
        columns = ["text", "text_pair", "split_group", *label_columns, *identity]
        staged[task] = (frame[~held_out], shaped["heldout"][columns], counts)

    if problems:
        raise SystemExit(
            f"fold {fold} of repetition {rep} cannot be trained as tlmtc requires:\n  "
            + "\n  ".join(problems)
            + "\n  Every label needs both classes on both sides of the fold. "
            "`make eval-folds` refuses to write\n  an assignment with such a fold, so "
            "this one was not built by it for these labels."
        )

    programmes = ec.programmes(exports)
    for task, (training, heldout, counts) in staged.items():
        label_columns = list(counts["heldout"])
        targets = {
            "training": _fold_dir(rep, fold) / f"{task}.csv",
            "heldout": _fold_dir(rep, fold) / f"{task}.heldout.csv",
        }
        targets["training"].parent.mkdir(parents=True, exist_ok=True)
        training.to_csv(targets["training"], index=False, encoding="utf-8")
        heldout.to_csv(targets["heldout"], index=False, encoding="utf-8")

        # Read back as the consumers will: the training CSV through pragmata's import and
        # transform, the held-out file with the bare pd.read_csv tlmtc applies to it.
        reread = {
            "training": build_tlmtc_frame(
                import_eval_train_frame(path=targets["training"], task=Task(task)),
                task=Task(task),
                mode="train",
            ),
            "heldout": pd.read_csv(targets["heldout"]),
        }
        for part, frame in reread.items():
            if _class_counts(frame, label_columns) != counts[part]:
                raise SystemExit(
                    f"{targets[part].relative_to(ws.ROOT)} does not read back as it was "
                    "staged - the CSV round trip changed its labels or its items."
                )
        if set(reread["training"]["split_group"]) & set(
            reread["heldout"]["split_group"]
        ):
            raise SystemExit(
                f"{task}: a split group is on both sides of fold {fold} once the staged "
                "files are read back."
            )

        for part, target in targets.items():
            prov = ws.provenance(
                script="scripts/eval/train_evaluators.py",
                inputs=[exports / p / f"{task}.csv" for p in programmes],
                task=task,
                part=part,
                shape="pragmata export rows" if part == "training" else "tlmtc items",
                fold=fold,
                **assignment,
                programmes=programmes,
                excluded_programmes=sorted(ec.EXCLUDED_PROGRAMMES),
                **stamp,
                row_filter="submitted",
                n_rows=len(training if part == "training" else heldout),
                n_items=len(reread[part]),
                label_columns=label_columns,
                item_class_counts=counts[part],
                output_sha256=ws.sha256_file(target),
            )
            ec.sidecar_path(target).write_text(
                json.dumps(prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            print(
                f"wrote {target.relative_to(ws.ROOT)} "
                f"({len(reread[part])} items; negative/positive per label: "
                f"{json.dumps(counts[part])})",
                file=sys.stderr,
            )
    return 0


def check_sequence_length(allow_noncanonical: bool = False) -> int:
    """Report how much of each task's input the configured sequence_length truncates.

    Trains nothing. Worth re-running whenever the export moves materially: truncation is
    silent, and grounding was found to be 100% truncated at the 1024 default, with a median
    need of ~4,100 tokens - the model never saw a complete grounding input.

    Measures what training will actually tokenize, by running the rows through pragmata's own
    import and transform rather than re-deriving them here. That matters twice over: which
    columns become `text`/`text_pair` is pragmata's decision (TEXT_COLUMNS_BY_TASK), and
    build_tlmtc_frame consolidates each item's responses by majority first - so the row count
    it yields is the grain the model sees, not the per-response grain of the staged CSV. An
    earlier version restated the column pairs and measured pre-consolidation rows, which made
    both the percentages and the row counts describe a dataset that never reaches tlmtc.

    Also prints per-label positive/negative counts at that same item grain. It is the one
    place that can: the counts `combine` prints are response rows, and the gap between the two
    is what decides whether tlmtc can give a label full class support across the split - the
    reason grounding is trained on fewer labels than it has.
    """
    from transformers import AutoTokenizer

    # Task is pragmata's own enum; the binding keeps its class name deliberately.
    _eval_api, Task, _src_root = ec.pragmata_eval()
    from pragmata.core.eval.imports import import_eval_train_frame
    from pragmata.core.eval.transforms import (
        build_tlmtc_frame,
        consolidate_labels_by_majority,
    )

    for task in ec.TASKS:
        # The checkpoint comes from the merged config, so the diagnostic always measures the
        # tokenizer the run will use rather than a copy of pragmata's default.
        config = _task_config(task)
        checkpoint = config.get("checkpoint")
        if not checkpoint:
            raise SystemExit(
                f"no `checkpoint` in {COMMON_CONFIG.relative_to(ws.ROOT)} - the "
                "diagnostic measures the configured tokenizer and will not guess one."
            )
        configured = config.get("sequence_length")

        task_enum = Task(task)
        csv_path, _sidecar = _training_csv(task, allow_noncanonical=allow_noncanonical)
        frame = import_eval_train_frame(path=csv_path, task=task_enum)

        # Counted over ALL of the task's labels, and so before the narrowing below: grounding's
        # two dropped labels are exactly the ones whose item counts have to be re-read on a
        # future export, and after narrowing they are no longer consolidated at all - the
        # column survives, but holding the representative row's raw value rather than the
        # majority. pragmata's own consolidation, so these are the numbers tlmtc would split.
        consolidated = consolidate_labels_by_majority(frame, task=task_enum)

        # Narrow exactly as `train` does, so what gets tokenised below is what the run
        # tokenises: the label set decides which row represents an item when its annotators
        # disagree, and therefore which text is measured.
        narrowed = _narrow_labels(task)
        tlmtc_frame = build_tlmtc_frame(frame, task=task_enum, mode="train")

        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        lengths = tlmtc_frame.apply(
            lambda row, tok=tokenizer: len(
                tok.encode(str(row["text"]), str(row["text_pair"]))
            ),
            axis=1,
        )

        print(f"--- {task} ({len(tlmtc_frame)} items, {checkpoint}) ---")
        for label in ec.LABELS[task]:
            n_true = int(consolidated[label].astype("int64").sum())
            dropped = (
                "" if narrowed is None or label in narrowed else "  <- not trained"
            )
            print(
                f"  {label}: {n_true} positive / {len(consolidated) - n_true} negative"
                f" (items){dropped}"
            )
        print(f"  median {int(lengths.median())} tokens, max {int(lengths.max())}")
        for limit in SEQUENCE_LIMITS:
            marker = "  <- configured" if limit == configured else ""
            print(
                f"  seq_len={limit}: {(lengths > limit).mean():.1%} still truncated{marker}"
            )
        print()
    return 0


def _inner_validation(run_dir: Path, config: dict) -> dict | None:
    """A finished run's best inner-validation value of its model-selection metric.

    The one number a configuration or a seed may be compared on without touching the
    held-out fold, and tlmtc writes it nowhere of its own: its `evaluation/` directory
    holds test-set metrics only. It survives in the Hugging Face Trainer state beside the
    checkpoints - `logs/checkpoint-*/trainer_state.json`, whose `best_metric` is the
    validation value at the checkpoint that was kept. Copied into the run's workspace
    record so that the comparison that is allowed is as easy to read as the one that is not.

    The state with the most steps is read: every state carries the best value so far, and
    the latest one carries the last. None when there is no state file, which is how a run
    with `transfer_learning` off, or a layout that has moved, shows up - recorded as
    absent rather than failing a run that has just finished training.
    """
    states = [
        (json.loads(path.read_text(encoding="utf-8")), path)
        for path in sorted((run_dir / "logs").glob("checkpoint-*/trainer_state.json"))
    ]
    if not states:
        return None
    state, path = max(states, key=lambda pair: pair[0].get("global_step") or 0)
    best_checkpoint = state.get("best_model_checkpoint")
    return {
        # tlmtc's default when the configuration names none (settings.py, 0.4.2).
        "metric": config.get("train_kwargs", {}).get(
            "best_model_metric", "roc_auc_macro"
        ),
        "best": state.get("best_metric"),
        "best_checkpoint": Path(best_checkpoint).name if best_checkpoint else None,
        "epochs_run": state.get("epoch"),
        "source": str(path.relative_to(run_dir)),
    }


def train(
    task: str,
    threshold_type: str | None = None,
    fold: int | None = None,
    seed: int | None = None,
    allow_noncanonical: bool = False,
    rep: int | None = None,
) -> int:
    """Train one task's evaluator at its committed configuration.

    The three tasks differ only in configuration, so they share this one path. What each
    value is and why it was chosen - including the levers tested and found not to help - is
    documented beside the values in configs/eval/training/, not restated here.

    Two things cannot be configuration and so are handled in code:

    - ``base_dir`` and ``labeled_data_path`` are machine-dependent, so they must not be
      committed to a config file; they are passed as overrides, which pragmata deep-merges
      over the config layer.
    - The label narrowing (ec.TRAINED_LABELS) reassigns a pragmata module-level mapping.
      EvalTrainSettings forbids extra keys, so it could not live in the YAML even as an
      ignored field. What that reassignment does and does not reach is in _narrow_labels.

    Checks run cheapest-first: the staged CSV before the GPU, because a missing or stale input
    is the likelier mistake and reporting it as a GPU problem sends the reader to the wrong
    machine.

    With ``fold`` the run is one of a cross-fit: it trains on that fold's remainder and is
    tested on the fold itself, in repetition ``rep`` of the folds (0, the primary one,
    unless named). Two tlmtc arguments carry that, both added to `train_kwargs` here
    because they are per-run facts and not configuration:

    - ``raw_test_csv`` - the staged held-out file. Given one, tlmtc makes no test split of
      its own: `test_size` is not read, and `validation_size` becomes a share of the
      training remainder instead of the whole pool.
    - ``run_id`` - ec.fold_run_id, which names task, repetition, fold, seed and
      configuration. Being
      deterministic makes it collide on a re-run, and tlmtc does not refuse an existing run
      directory: it REUSES the split parquets it finds there and trains on them, whatever
      the inputs now say. So an existing directory is refused here.

    A fold run trains at its repetition's seed - seed + r of the assignment, read from
    the staged inputs, however many draws of the repetition were rejected before it was
    dealt - so that the runs of R repetitions differ in partition and in seed together. ``seed`` overrides it for one run, which is then a run of its
    own under its own id; fold_run says exactly what a seed varies. Neither belongs to
    the single-split run, which keeps the pinned configuration untouched, seed included,
    because published numbers stand on it.
    """
    if fold is None and (seed is not None or rep is not None):
        raise SystemExit(
            "--seed and --rep belong to a fold run (--fold): the single-split run is the "
            "pinned configuration,\n  seed included, and published numbers stand on it."
        )
    rep = rep or 0
    eval_api, Task, src_root = ec.pragmata_eval()
    config = _task_config(task)

    if threshold_type is not None:
        # Rejected rather than applied where it cannot do anything. threshold_type is read by
        # tlmtc only when threshold_optimization is on, and grounding and generation pin that
        # off deliberately - so the override was accepted, announced, and silently discarded,
        # which is the worst of the three outcomes for anyone reading a run log afterwards.
        if not config.get("train_kwargs", {}).get("threshold_optimization"):
            raise SystemExit(
                f"--threshold-type {threshold_type} would do nothing for {task}: "
                f"configs/eval/training/{task}.yaml\n"
                "  pins threshold_optimization: false, and threshold_type is only read when "
                "it is on.\n"
                "  That pin is a finding, not an oversight - the optimiser degenerates on this "
                "task; see\n"
                "  the config's own comments. --threshold-type applies to retrieval."
            )
        config.setdefault("train_kwargs", {})["threshold_type"] = threshold_type
        print(f"threshold_type overridden to {threshold_type}", file=sys.stderr)

    csv_path, sidecar = _training_csv(task, fold, allow_noncanonical, rep)
    heldout_path = None
    if fold is not None:
        heldout_path, _heldout_sidecar = _heldout_csv(
            task, fold, sidecar, allow_noncanonical, rep
        )
        if seed is None:
            seed = int(sidecar["rep_seed"])
        identity = fold_run(task, rep, fold, seed, config)
        config, seed = identity.config, identity.seed
        run_dir = ec.TRAIN_OUTPUTS / identity.run_id
        if run_dir.exists():
            raise SystemExit(
                f"{run_dir.relative_to(ws.ROOT)} already exists. tlmtc would reuse the "
                "split parquets in it rather\n  than the staged inputs, so a fold is "
                "never retrained in place. Move or delete the\n  directory first."
            )
        config["train_kwargs"].update(
            raw_test_csv=str(heldout_path), run_id=identity.run_id
        )

    # The whole resolved configuration, once, before anything expensive. pragmata forwards
    # train_kwargs to tlmtc verbatim without validating it, so a key tlmtc does not read is
    # accepted in silence; echoing the merged result at least puts it in the run log next to
    # the metrics it did not affect.
    print(
        f"resolved config: {json.dumps(config, sort_keys=True, ensure_ascii=False)}",
        file=sys.stderr,
    )

    ec.require_gpu(use_cpu=bool(config.get("train_kwargs", {}).get("use_cpu")))
    _narrow_labels(task)

    print(
        f"training {task} from {csv_path.relative_to(ws.ROOT)} "
        f"(seq_len={config.get('sequence_length', 1024)})",
        file=sys.stderr,
    )
    result = _train(
        eval_api,
        base_dir=str(ws.DATA_DIR),
        labeled_data_path=str(csv_path),
        task=Task(task),
        **config,
    )

    # A provenance record inside the run directory, because that directory is what gets pushed
    # off the GPU box and read months later. Neither sidecar already in there covers the input
    # side: pragmata's pragmata_train.meta.json carries run_id, task and a timestamp, and
    # tlmtc's train_run_meta.json carries the model-side settings it received - but nothing
    # names which CSV, which freeze, or which commit of this workspace produced them, and the
    # split seed and epoch ceiling are absent from both as well. The `.workspace.` infix is
    # load-bearing: data/eval/ is pragmata's tool tree by the ownership rule in docs/report-deliverables.md,
    # so a file this workspace wrote there has to say so in its name.
    record = ws.provenance(
        script="scripts/eval/train_evaluators.py",
        inputs=[csv_path, *([heldout_path] if heldout_path else [])],
        pragmata_src=src_root,
        task=task,
        run_id=result.paths.run_id,
        training_csv=str(csv_path.relative_to(ws.ROOT)),
        training_csv_sha256=ws.sha256_file(csv_path),
        # The staged CSV's own stamp, carried over: a null freeze date with
        # canonical_freeze false is a run trained on a development tree.
        freeze_date=sidecar.get("freeze_date"),
        canonical_freeze=sidecar.get("canonical_freeze"),
        export_sha256=sidecar.get("export_sha256"),
        # Null for a single-split run, and that null is what makes it one: run resolution
        # reads `fold` to tell a fold run from a single-model run. For a cross-fit run
        # these name the fold it held out and the assignment that defined it, which is
        # what `predict --population fold` checks before it lets this model near a
        # held-out file - and rep, fold, seed, config and trained_labels are what its run
        # id is recomputed from (ec.recorded_fold_run_id). rep is the repetition of the
        # folds it belongs to and rep_seed that repetition's own seed, which `seed`
        # equals unless the run was given another.
        fold=fold,
        rep=sidecar.get("rep"),
        rep_seed=sidecar.get("rep_seed"),
        seed=seed,
        config_sha256=ec.training_config_sha256(config, list(ec.TRAINED_LABELS[task])),
        trained_labels=list(ec.TRAINED_LABELS[task]),
        inner_validation=_inner_validation(Path(result.paths.run_dir), config),
        k=sidecar.get("k"),
        folds_csv=sidecar.get("folds_csv"),
        folds_sha256=sidecar.get("folds_sha256"),
        heldout_csv=str(heldout_path.relative_to(ws.ROOT)) if heldout_path else None,
        heldout_csv_sha256=ws.sha256_file(heldout_path) if heldout_path else None,
        config=config,
    )
    (Path(result.paths.run_dir) / "train_provenance.workspace.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"SUCCESS: {result.paths.run_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    combine_parser = sub.add_parser(
        "combine", help="Pool the frozen export into one training CSV per task"
    )
    ec.add_common_args(combine_parser)
    combine_parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help=(
            "Stage one cross-fitting fold instead: the training remainder and the "
            "held-out file, under data/eval-inputs/training/rep<r>-fold<k>/."
        ),
    )
    combine_parser.add_argument(
        "--rep",
        type=int,
        default=None,
        help="With --fold: which repetition of the folds (default: 0, the primary).",
    )
    combine_parser.add_argument(
        "--folds",
        type=Path,
        default=ec.FOLDS_CSV,
        help="Fold assignment to cut by (default: the committed configs/eval/folds/).",
    )

    seqlen_parser = sub.add_parser(
        "check-sequence-length",
        help="Diagnostic: how much of each task's input the default truncates",
    )
    seqlen_parser.add_argument(
        "--allow-noncanonical",
        action="store_true",
        help=(
            "Use inputs staged from a tree that is not the pinned freeze. They carry no "
            "freeze date, and nor does anything made from them: development only."
        ),
    )

    train_parser = sub.add_parser(
        "train",
        help="Train one task's evaluator (grounding is slow, 2+ hours)",
    )
    train_parser.add_argument("task", choices=list(ec.TASKS))
    train_parser.add_argument(
        "--threshold-type",
        choices=["label", "global"],
        default=None,
        help=(
            "Override threshold_optimization's mode for one run. Retrieval only: the other "
            "two tasks pin threshold_optimization off, where this would change nothing, and "
            "passing it there is refused rather than ignored. Default: the task's own pin "
            "(global for retrieval)."
        ),
    )

    train_parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help=(
            "Train one run of the cross-fit: on that fold's training remainder, tested on "
            "the fold, as run <task>-rep<r>-fold<k>-s<seed>-c<config hash>. Default: the "
            "single-split run."
        ),
    )
    train_parser.add_argument(
        "--rep",
        type=int,
        default=None,
        help="With --fold: which repetition of the folds (default: 0, the primary).",
    )
    train_parser.add_argument(
        "--allow-noncanonical",
        action="store_true",
        help=(
            "Use inputs staged from a tree that is not the pinned freeze. They carry no "
            "freeze date, and nor does anything made from them: development only."
        ),
    )
    train_parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=(
            "With --fold: the seed of this run's validation split, model initialisation "
            "and batch order. Default: the seed of the run's repetition of the folds."
        ),
    )

    args = parser.parse_args()

    if args.command == "combine":
        exports = ec.resolve_exports(args.exports)
        if args.fold is None:
            if args.rep is not None:
                raise SystemExit("--rep belongs to a fold (--fold).")
            return combine(exports)
        return combine_fold(exports, args.fold, args.folds, args.rep or 0)
    if args.command == "check-sequence-length":
        return check_sequence_length(args.allow_noncanonical)
    return train(
        args.task,
        args.threshold_type,
        args.fold,
        args.seed,
        args.allow_noncanonical,
        args.rep,
    )


if __name__ == "__main__":
    raise SystemExit(main())
