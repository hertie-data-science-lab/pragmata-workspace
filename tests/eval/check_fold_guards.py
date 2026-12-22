#!/usr/bin/env python3
"""Negative checks for the cross-fit: every case here is one a guard must REFUSE.

  PRAGMATA_EVAL_SRC=<pragmata checkout>/src .venv/bin/python tests/eval/check_fold_guards.py

`check_folds.py` shows that the fold pipeline does what it should on generated data. This
file shows that it does not do what it should not: each check sets up one way of getting a
model's predictions onto items it trained on, or one population filed under another's name,
and passes only if the scripts refuse it with the message that names the cause. Same
generated workspace, same stand-in for tlmtc, nothing real read or written.

A guard nobody exercises is indistinguishable from no guard, so each check names the
mutation it kills - the one-line weakening of the guarded code under which this file, and
not `check_folds.py`, goes red:

| Check | Mutation it kills |
|---|---|
| latest is never a fold run | `resolve_evaluator_run` keeps fold runs among the "latest" candidates |
| a fold run stands for no population | `resolve_evaluator_run` returns a named run without reading its `fold` |
| a fold run is not "the evaluator" in a report | the same, reached through `evaluator_report.py` |
| a single-model run predicts no fold | `resolve_fold_run` accepts a run whose record has `fold: null` |
| a run that cannot say is unusable | either resolver treats a missing training record as "not a fold run" |
| a fold share is not the population | `stage_corpus` records a fold's share as population `corpus` |
| a share filed as the corpus is still a share | `discover_predictions` goes by the population a record names and not by the fold its input was staged for |
| a renamed run is not the run | `check_fold_run` does not compare the directory's name with the id its record implies |
| another seed or configuration is another run | `fold_run_id` leaves the seed, or the configuration hash, out of the id |
| another assignment's fold is another fold | `check_fold_run` compares the fold index and not the assignment hash |
| another repetition's run has seen the fold | `check_fold_run` compares the fold index and the assignment hash and not the repetition |
| a held-out file is its own fold's | `_heldout_csv` skips `require_current_folds` |
| a fold of another repetition is another fold | `require_current_folds` does not compare the staged file's repetition |
| a held-out file is its training CSV's twin | `_heldout_csv` does not compare the pair's assignment hashes |
| a development tree is not the freeze | `export_stamp` writes the pinned date for any tree, or `require_fresh_staged_csv` takes a sidecar without `canonical_freeze: true` |
| a relabelled export is another export | `record_folds` compares record ids and not `export_sha256` |
| a corpus share carries its assignment's freeze | `staged_csv` leaves `corpus-fold` out of the freeze check |
| a run trained on another export is another run | `check_fold_run` does not compare the run's `export_sha256` with the staged file's |
| an assignment keyed another way is unusable | `load_folds` does not compare the assignment's `query_key_version` with the code's |
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "eval"))

import check_folds as cf
import eval_common as ec
import evaluator_report as er
import pandas as pd
import predict_evaluators as pe
import score_synthetic_predictions as ss
import train_evaluators as te
import workspace as ws

FOLDS = (1, 2)  # the folds staged and trained here; enough for every case below


def stage(exports: Path, corpus_dir: Path, folds_path: Path) -> None:
    """Everything a cross-fit of two folds needs, and the two whole populations."""
    for fold in FOLDS:
        assert te.combine_fold(exports, fold, folds_path) == 0
        assert pe.stage_annotated(exports, fold, folds_path) == 0
        assert pe.stage_corpus(corpus_dir, fold, folds_path) == 0
    assert te.combine_fold(exports, FOLDS[0], folds_path, rep=1) == 0
    assert pe.stage_annotated(exports, FOLDS[0], folds_path, rep=1) == 0
    assert te.combine(exports) == 0
    assert pe.stage_annotated(exports) == 0
    assert pe.stage_corpus(corpus_dir) == 0


def train_runs(calls: dict) -> dict[str, str]:
    """Generation: a fold run, then a single-model run, then NEWER fold runs - fold 2,
    and fold 1 of a second repetition. Retrieval: one fold run and nothing else. Returns
    the run ids by role."""
    runs = {}
    assert te.train("generation", fold=1) == 0
    runs["fold1"] = calls["train"]["run_id"]
    assert te.train("generation") == 0
    runs["single"] = calls["train"]["run_id"]
    assert te.train("generation", fold=2) == 0
    runs["fold2"] = calls["train"]["run_id"]
    assert te.train("generation", fold=1, rep=1) == 0
    runs["rep1_fold1"] = calls["train"]["run_id"]
    assert te.train("retrieval", fold=1) == 0
    runs["retrieval_fold1"] = calls["train"]["run_id"]
    return runs


def check_latest_is_never_a_fold_run(ctx) -> None:
    # The newest generation runs are fold runs. "Latest" must still mean the single-model
    # run.
    assert ec.resolve_evaluator_run("generation").run_id == ctx.runs["single"]
    final = pe.predict("generation", "annotated", use_cpu=True)
    assert final.name == f"{ctx.runs['single']}-annotated"
    # Retrieval has nothing but a fold run, and that is no evaluator to fall back on.
    cf._refuses(lambda: ec.resolve_evaluator_run("retrieval"), "never\n  taken as")
    cf._refuses(
        lambda: pe.predict("retrieval", "annotated", use_cpu=True),
        "no single-model evaluator",
    )


def check_fold_run_stands_for_no_population(ctx) -> None:
    for population in ("annotated", "corpus"):
        cf._refuses(
            lambda population=population: pe.predict(
                "generation",
                population,
                evaluator_run_id=ctx.runs["fold1"],
                use_cpu=True,
                overwrite=True,
            ),
            "is fold 1 of a cross-fit",
        )


def check_fold_run_is_not_the_evaluator_in_a_report(ctx) -> None:
    # No run named: retrieval's only run is a fold run, so there is nothing to report on.
    cf._refuses(lambda: er.metrics({}, None), "no single-model evaluator")
    cf._refuses(
        lambda: er.metrics({"retrieval": ctx.runs["retrieval_fold1"]}, None),
        "is fold 1 of a cross-fit",
    )
    cf._refuses(
        lambda: er.calibration(
            {"retrieval": ctx.runs["retrieval_fold1"]},
            None,
            use_cpu=True,
            batch_size=None,
        ),
        "is fold 1 of a cross-fit",
    )


def check_single_model_run_predicts_no_fold(ctx) -> None:
    for population in pe.FOLD_POPULATIONS:
        cf._refuses(
            lambda population=population: pe.predict(
                "generation",
                population,
                fold=1,
                evaluator_run_id=ctx.runs["single"],
                use_cpu=True,
            ),
            "is a single-model run",
        )


def check_run_that_cannot_say_is_unusable(ctx) -> None:
    # A copy of the fold run with its training record removed: by name and by every other
    # file it is a finished run, and nothing in it says what it held out.
    mute = ec.TRAIN_OUTPUTS / "generation-mute"
    shutil.copytree(ec.TRAIN_OUTPUTS / ctx.runs["fold2"], mute)
    (mute / ec.TRAIN_RECORD).unlink()
    try:
        cf._refuses(
            lambda: ec.resolve_evaluator_run("generation", "generation-mute"),
            "cannot be established",
        )
        cf._refuses(
            lambda: ec.resolve_fold_run("generation", "generation-mute"),
            "cannot be established",
        )
        # ...and it is the newest directory for the task, yet not "the latest".
        assert ec.resolve_evaluator_run("generation").run_id == ctx.runs["single"]
    finally:
        shutil.rmtree(mute)


def check_fold_share_is_not_the_population(ctx) -> None:
    share = pe.predict("generation", "corpus-fold", fold=1, use_cpu=True)
    assert share.name == f"{ctx.runs['fold1']}-corpus-fold"
    # One fold's fifth of the corpus is on disk and the corpus is not: discovery must find
    # nothing, and must not accept the share when it is named. Asked for as one model's
    # prediction, which a share is - so that only its population keeps it out.
    cf._refuses(
        lambda: ss.discover_predictions("corpus", [], cross_fitted=False),
        "no single-model prediction directory for population 'corpus'",
    )
    cf._refuses(
        lambda: ss.discover_predictions("corpus", [share.name], cross_fitted=False),
        "holds population 'corpus-fold'",
    )


def check_share_filed_as_the_corpus_is_still_a_share(ctx) -> None:
    # The layout before `corpus-fold` existed, as it stands on a box that predicted a
    # fold then: `<run>-corpus`, population `corpus`, nothing about the predicting run's
    # fold - and an input that was staged for fold 1.
    share = ec.PREDICTION_OUTPUTS / f"{ctx.runs['fold1']}-corpus-fold"
    old = ec.PREDICTION_OUTPUTS / "generation-fold1-corpus"
    shutil.copytree(share, old)
    record_path = old / "predict_provenance.workspace.json"
    record = json.loads(record_path.read_text())
    assert record["input_provenance"]["fold"] == 1
    record.pop("evaluator_fold")
    record.update(
        population="corpus", prediction_id=old.name, evaluator_run_id="generation-fold1"
    )
    record_path.write_text(json.dumps(record))
    try:
        cf._refuses(
            lambda: ss.discover_predictions("corpus", [], cross_fitted=False),
            "no single-model prediction directory for population 'corpus'",
        )
        cf._refuses(
            lambda: ss.discover_predictions("corpus", [old.name], cross_fitted=False),
            "is fold 1's share of 'corpus', not the population",
        )
    finally:
        shutil.rmtree(old)


def check_renamed_run_is_not_the_run(ctx) -> None:
    # The fold 2 run under another name: what a configuration search leaves behind when
    # it moves a run aside, and what would let that run supply the fold's predictions.
    renamed = ec.TRAIN_OUTPUTS / "generation-fold2-cfgA"
    shutil.copytree(ec.TRAIN_OUTPUTS / ctx.runs["fold2"], renamed)
    try:
        cf._refuses(
            lambda: pe.predict(
                "generation",
                "fold",
                fold=2,
                evaluator_run_id=renamed.name,
                use_cpu=True,
            ),
            "does not hold the run it is named for",
        )
    finally:
        shutil.rmtree(renamed)


def check_other_seed_or_configuration_is_another_run(ctx) -> None:
    # Fold 2 was trained at seed 42 and the committed configuration. Asked for another
    # seed, or with the committed configuration changed, there is no such run - and the
    # one that exists must not be taken for it.
    cf._refuses(
        lambda: pe.predict("generation", "fold", fold=2, seed=7, use_cpu=True),
        "generation-rep0-fold2-s7-",
    )
    committed = te._task_config

    def changed(task: str) -> dict:
        config = committed(task)
        config["train_kwargs"]["train_epochs"] += 1
        return config

    te._task_config = changed
    try:
        cf._refuses(
            lambda: pe.predict("generation", "fold", fold=2, use_cpu=True),
            "no evaluator run",
        )
    finally:
        te._task_config = committed
    # Unchanged, the same call finds the run.
    final = pe.predict("generation", "fold", fold=2, use_cpu=True)
    assert final.name == f"{ctx.runs['fold2']}-fold"


def check_other_assignment_is_another_fold(ctx) -> None:
    # Fold 1 staged from a second assignment: same K, same fold index, other items.
    other = cf._write_assignment(
        ctx.base / "folds-b",
        ctx.exports,
        ctx.corpus,
        seed=cf.SEED + 1,
    )
    assert pe.stage_annotated(ctx.exports, 1, other) == 0
    try:
        # The run that held fold 1 of the committed assignment out, named outright:
        # same repetition, same fold index, and it has trained on these items.
        cf._refuses(
            lambda: pe.predict(
                "generation",
                "fold",
                fold=1,
                evaluator_run_id=ctx.runs["fold1"],
                use_cpu=True,
            ),
            "has seen these items",
        )
        # Left to derive the run, prediction looks for one at THIS assignment's seed,
        # and there is none: the other assignment's run is not picked up in its place.
        cf._refuses(
            lambda: pe.predict("generation", "fold", fold=1, use_cpu=True),
            f"no evaluator run 'generation-rep0-fold1-s{cf.SEED + 1}-",
        )
    finally:
        assert pe.stage_annotated(ctx.exports, 1, ctx.folds_path) == 0


def check_other_repetitions_run_has_seen_the_fold(ctx) -> None:
    # Fold 1 twice over: repetition 0's and repetition 1's. Same assignment file, same
    # hash, same fold number, each run genuinely the run it is named for - and each
    # trained on most of the other's held-out queries.
    ours = pd.read_csv(pe.staged_csv("generation", "fold", 1)[0])
    theirs = pd.read_csv(te._fold_dir(1, 1) / "generation.csv")
    assert set(ours["record_uuid"]) & set(theirs["record_uuid"])
    for rep, other in ((0, "rep1_fold1"), (1, "fold1")):
        cf._refuses(
            lambda rep=rep, other=other: pe.predict(
                "generation",
                "fold",
                fold=1,
                rep=rep,
                evaluator_run_id=ctx.runs[other],
                use_cpu=True,
            ),
            "has seen these items",
        )
    # The corpus is held to it as well: repetition 0's share of it for fold 1 is not
    # repetition 1's fold-1 run's to predict.
    cf._refuses(
        lambda: pe.predict(
            "generation",
            "corpus-fold",
            fold=1,
            evaluator_run_id=ctx.runs["rep1_fold1"],
            use_cpu=True,
        ),
        "has seen these items",
    )
    # A fold population filed under the other repetition's name is refused before any
    # run is looked for.
    moved = pe._population_dir("fold", 1, 2)
    shutil.copytree(pe._population_dir("fold", 1, 1), moved)
    try:
        cf._refuses(
            lambda: pe.predict("generation", "fold", fold=1, rep=2, use_cpu=True),
            "was staged for repetition 1 of the folds, not 2",
        )
    finally:
        shutil.rmtree(moved)
    # Each fold with its own run is what is allowed.
    final = pe.predict("generation", "fold", fold=1, rep=1, use_cpu=True)
    assert final.name == f"{ctx.runs['rep1_fold1']}-fold"


def _swap_heldout(source: Path, fold: int):
    """Put another staging's generation held-out file and sidecar in place of fold
    ``fold``'s; returns the function that puts the originals back."""
    target = te._fold_dir(0, fold) / "generation.heldout.csv"
    kept = {}
    for path, other in (
        (target, source),
        (ec.sidecar_path(target), ec.sidecar_path(source)),
    ):
        kept[path] = path.read_bytes()
        shutil.copyfile(other, path)

    def restore() -> None:
        for path, content in kept.items():
            path.write_bytes(content)

    return restore


def check_heldout_file_is_its_own_folds(ctx) -> None:
    # Fold 2's held-out file where fold 1's should be: a valid, fresh file of the same
    # assignment, and the items fold 1's run is about to train on.
    restore = _swap_heldout(te._fold_dir(0, 2) / "generation.heldout.csv", 1)
    try:
        cf._refuses(
            lambda: te.train("generation", fold=1, seed=99),
            "was staged for fold 2, not 1",
        )
    finally:
        restore()


def check_fold_of_another_repetition_is_another_fold(ctx) -> None:
    # Fold 1 of repetition 1 where fold 1 of repetition 0 should be: the same fold
    # number, the same assignment file with the same hash, fresh - and a different set
    # of queries, most of which repetition 0's fold 1 run is about to train on.
    other = te._fold_dir(1, 1) / "generation.heldout.csv"
    ours = pd.read_csv(te._fold_dir(0, 1) / "generation.csv")
    theirs = pd.read_csv(other)
    assert set(ours["split_group"]) & set(theirs["split_group"])
    restore = _swap_heldout(other, 1)
    try:
        cf._refuses(
            lambda: te.train("generation", fold=1, seed=99),
            "was staged for repetition 1 of the folds, not 0",
        )
    finally:
        restore()
    # ...and the whole directory under the other repetition's name is no better.
    moved = te._fold_dir(2, 1)
    shutil.copytree(te._fold_dir(1, 1), moved)
    try:
        cf._refuses(
            lambda: te.train("generation", fold=1, rep=2),
            "was staged for repetition 1 of the folds, not 2",
        )
    finally:
        shutil.rmtree(moved)


def check_heldout_file_is_its_training_csvs_twin(ctx) -> None:
    # Fold 1 of ANOTHER assignment as the held-out file: it says fold 1, its own
    # assignment is on disk and unchanged, and it is not the complement of the training
    # CSV beside it.
    other = cf._write_assignment(
        ctx.base / "folds-c",
        ctx.exports,
        ctx.corpus,
        seed=cf.SEED + 2,
    )
    elsewhere = ctx.base / "eval-inputs" / "training-c"
    here, te.TRAINING_INPUTS = te.TRAINING_INPUTS, elsewhere
    try:
        assert te.combine_fold(ctx.exports, 1, other) == 0
    finally:
        te.TRAINING_INPUTS = here
    restore = _swap_heldout(elsewhere / "rep0-fold1" / "generation.heldout.csv", 1)
    try:
        cf._refuses(
            lambda: te.train("generation", fold=1, seed=99),
            "cut by different fold assignments",
        )
    finally:
        restore()


def _development_tree(ctx) -> Path:
    """The same export, byte for byte, anywhere but where the freeze is pinned."""
    dev = ctx.base / "dev-exports"
    if not dev.exists():
        shutil.copytree(ctx.exports, dev)
    return dev


def check_development_tree_is_not_the_freeze(ctx) -> None:
    dev = _development_tree(ctx)
    # Same bytes as the freeze, so the assignment fits it. It is still not the freeze.
    assert te.combine_fold(dev, 3, ctx.folds_path) == 0
    assert pe.stage_annotated(dev, 3, ctx.folds_path) == 0
    staged = te._fold_dir(0, 3) / "generation.csv"
    sidecar = json.loads(ec.sidecar_path(staged).read_text())
    assert sidecar["freeze_date"] is None and sidecar["canonical_freeze"] is False
    assert sidecar["export_sha256"] == ec.export_sha256(ctx.exports)

    cf._refuses(lambda: te.train("generation", fold=3), "which is not the pinned")
    cf._refuses(
        lambda: pe.predict("generation", "fold", fold=3, use_cpu=True),
        "which is not the pinned",
    )
    # The single-split staging is stamped the same way.
    here, te.TRAINING_INPUTS = te.TRAINING_INPUTS, ctx.base / "eval-inputs" / "dev"
    try:
        assert te.combine(dev) == 0
        cf._refuses(lambda: te.train("generation"), "which is not the pinned")
    finally:
        te.TRAINING_INPUTS = here

    # A sidecar that does not say either way is not taken for the freeze: before the
    # stamp existed, every tree was given the pinned date.
    silent = {k: v for k, v in sidecar.items() if k != "canonical_freeze"}
    ec.sidecar_path(staged).write_text(
        json.dumps({**silent, "freeze_date": ec.FREEZE_DATE})
    )
    try:
        cf._refuses(lambda: te.train("generation", fold=3), "does not say whether")
    finally:
        ec.sidecar_path(staged).write_text(json.dumps(sidecar))

    # On purpose it trains and predicts - and both records say what they stand on.
    assert te.train("generation", fold=3, allow_noncanonical=True) == 0
    run_id = ctx.calls["train"]["run_id"]
    record = json.loads((ec.TRAIN_OUTPUTS / run_id / ec.TRAIN_RECORD).read_text())
    assert record["freeze_date"] is None and record["canonical_freeze"] is False
    final = pe.predict(
        "generation", "fold", fold=3, use_cpu=True, allow_noncanonical=True
    )
    record = json.loads((final / "predict_provenance.workspace.json").read_text())
    assert record["input_provenance"]["canonical_freeze"] is False
    assert "freeze_date" not in record["input_provenance"]


def check_relabelled_export_is_another_export(ctx) -> None:
    relabelled = ctx.base / "relabelled-exports"
    shutil.copytree(ctx.exports, relabelled)
    path = relabelled / "alpha" / "generation.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "helpful"] = not bool(frame.loc[0, "helpful"])
    frame.to_csv(path, index=False)
    # Every record is where it was; one annotator's one label is not.
    before = ec.pool_submitted(ctx.exports)["generation"]
    after = ec.pool_submitted(relabelled)["generation"]
    assert list(after["record_uuid"]) == list(before["record_uuid"])
    cf._refuses(
        lambda: te.combine_fold(relabelled, 1, ctx.folds_path),
        "was not built from the export",
    )
    cf._refuses(
        lambda: pe.stage_annotated(relabelled, 1, ctx.folds_path),
        "was not built from the export",
    )


def check_corpus_share_carries_its_assignments_freeze(ctx) -> None:
    # An assignment built on a development tree, and fold 3's share of the corpus cut by
    # it. The corpus is the same corpus; the annotated items in the share are held out by
    # an assignment that is not the pinned freeze's.
    dev_folds = cf._write_assignment(
        ctx.base / "folds-dev", _development_tree(ctx), ctx.corpus
    )
    assert pe.stage_corpus(ctx.base / "corpus", 3, dev_folds) == 0
    try:
        cf._refuses(
            lambda: pe.staged_csv("generation", "corpus-fold", 3),
            "which is not the pinned",
        )
        _path, sidecar = pe.staged_csv(
            "generation", "corpus-fold", 3, allow_noncanonical=True
        )
        assert sidecar["freeze_date"] is None and sidecar["canonical_freeze"] is False
    finally:
        shutil.rmtree(pe._population_dir("corpus-fold", 3))


def check_run_trained_on_another_export_is_another_run(ctx) -> None:
    # A re-export with one label changed, and an assignment for it whose bytes are the
    # ones the run was trained under: same records, same folds, another export.
    relabelled = ctx.base / "relabelled-exports-b"
    shutil.copytree(ctx.exports, relabelled)
    path = relabelled / "alpha" / "generation.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "helpful"] = not bool(frame.loc[0, "helpful"])
    frame.to_csv(path, index=False)
    folds_b = ctx.base / "folds-relabelled" / "folds.csv"
    folds_b.parent.mkdir()
    shutil.copy2(ctx.folds_path, folds_b)
    sidecar = json.loads(ec.sidecar_path(ctx.folds_path).read_text())
    ec.sidecar_path(folds_b).write_text(
        json.dumps({**sidecar, **ec.export_stamp(relabelled)})
    )
    assert ws.sha256_file(folds_b) == ws.sha256_file(ctx.folds_path)

    assert pe.stage_annotated(relabelled, 1, folds_b) == 0
    try:
        cf._refuses(
            lambda: pe.predict(
                "generation", "fold", fold=1, use_cpu=True, allow_noncanonical=True
            ),
            "was trained on the export hashing",
        )
    finally:
        assert pe.stage_annotated(ctx.exports, 1, ctx.folds_path) == 0


def check_assignment_keyed_another_way_is_unusable(ctx) -> None:
    # The assignment as an earlier key would have left it: the same file, a sidecar that
    # names version 1 - or, as before the version was recorded, names none.
    sidecar_path = ec.sidecar_path(ctx.folds_path)
    original = sidecar_path.read_text()
    sidecar = json.loads(original)
    assert sidecar["query_key_version"] == ec.QUERY_KEY_VERSION
    older = [
        {**sidecar, "query_key_version": ec.QUERY_KEY_VERSION - 1},
        {k: v for k, v in sidecar.items() if k != "query_key_version"},
    ]
    try:
        for stale in older:
            sidecar_path.write_text(json.dumps(stale))
            for call in (
                lambda: ec.load_folds(ctx.folds_path),
                lambda: te.combine_fold(ctx.exports, 1, ctx.folds_path),
                lambda: pe.stage_annotated(ctx.exports, 1, ctx.folds_path),
                # The corpus rule is where it bites: an unannotated answer to an
                # annotated question is found by key, or not at all.
                lambda: pe.stage_corpus(ctx.base / "corpus", 1, ctx.folds_path),
            ):
                cf._refuses(call, "was keyed under query key version 1")
    finally:
        sidecar_path.write_text(original)


CHECKS = {
    "latest is never a fold run": check_latest_is_never_a_fold_run,
    "a fold run stands for no population": check_fold_run_stands_for_no_population,
    'a fold run is not "the evaluator" in a report': (
        check_fold_run_is_not_the_evaluator_in_a_report
    ),
    "a single-model run predicts no fold": check_single_model_run_predicts_no_fold,
    "a run that cannot say is unusable": check_run_that_cannot_say_is_unusable,
    "a fold share is not the population": check_fold_share_is_not_the_population,
    "a share filed as the corpus is still a share": (
        check_share_filed_as_the_corpus_is_still_a_share
    ),
    "a renamed run is not the run": check_renamed_run_is_not_the_run,
    "another seed or configuration is another run": (
        check_other_seed_or_configuration_is_another_run
    ),
    "another assignment's fold is another fold": check_other_assignment_is_another_fold,
    "another repetition's run has seen the fold": (
        check_other_repetitions_run_has_seen_the_fold
    ),
    "a held-out file is its own fold's": check_heldout_file_is_its_own_folds,
    "a fold of another repetition is another fold": (
        check_fold_of_another_repetition_is_another_fold
    ),
    "a held-out file is its training CSV's twin": (
        check_heldout_file_is_its_training_csvs_twin
    ),
    "a development tree is not the freeze": check_development_tree_is_not_the_freeze,
    "a relabelled export is another export": check_relabelled_export_is_another_export,
    "a corpus share carries its assignment's freeze": (
        check_corpus_share_carries_its_assignments_freeze
    ),
    "a run trained on another export is another run": (
        check_run_trained_on_another_export_is_another_run
    ),
    "an assignment keyed another way is unusable": (
        check_assignment_keyed_another_way_is_unusable
    ),
}


def main() -> int:
    pooled, corpus = cf.synthetic_export()
    with cf.scratch_workspace(pooled, corpus) as (base, exports, folds_path):
        calls = cf.use_stand_in_tlmtc()
        stage(exports, base / "corpus", folds_path)
        ctx = SimpleNamespace(
            calls=calls,
            runs=train_runs(calls),
            base=base,
            exports=exports,
            folds_path=folds_path,
            corpus=corpus,
        )
        for name, check in CHECKS.items():
            check(ctx)
            print(f"ok  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
