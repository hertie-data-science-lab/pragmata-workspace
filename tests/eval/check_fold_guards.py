#!/usr/bin/env python3
"""Negative checks for the cross-fit: every case here is one a guard must REFUSE.

  PRAGMATA_EVAL_SRC=<pragmata checkout>/src .venv/bin/python tests/eval/check_fold_guards.py

`check_folds.py` shows that the fold pipeline does what it should on generated data. This
file shows that it does not do what it should not: each check sets up one way of training a
fold's model on the items it is meant to hold out, or on data that is not the data it will
be said to stand on, and passes only if the scripts refuse it with the message that names
the cause. Same
generated workspace, same stand-in for tlmtc, nothing real read or written.

A guard nobody exercises is indistinguishable from no guard, so each check names the
mutation it kills - the one-line weakening of the guarded code under which this file, and
not `check_folds.py`, goes red:

| Check | Mutation it kills |
|---|---|
| a held-out file is its own fold's | `_heldout_csv` skips `require_current_folds` |
| a fold of another repetition is another fold | `require_current_folds` does not compare the staged file's repetition |
| a held-out file is its training CSV's twin | `_heldout_csv` does not compare the pair's assignment hashes |
| a development tree is not the freeze | `export_stamp` writes the pinned date for any tree, or `require_fresh_staged_csv` takes a sidecar without `canonical_freeze: true` |
| a relabelled export is another export | `record_folds` compares record ids and not `export_sha256` |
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
import pandas as pd
import train_evaluators as te

FOLDS = (1, 2)  # the folds staged here; enough for every case below


def stage(exports: Path, folds_path: Path) -> None:
    """Two folds' training remainders and held-out files, the first of them in a second
    repetition as well, and the single split's pool."""
    for fold in FOLDS:
        assert te.combine_fold(exports, fold, folds_path) == 0
    assert te.combine_fold(exports, FOLDS[0], folds_path, rep=1) == 0
    assert te.combine(exports) == 0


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
    staged = te._fold_dir(0, 3) / "generation.csv"
    sidecar = json.loads(ec.sidecar_path(staged).read_text())
    assert sidecar["freeze_date"] is None and sidecar["canonical_freeze"] is False
    assert sidecar["export_sha256"] == ec.export_sha256(ctx.exports)

    cf._refuses(lambda: te.train("generation", fold=3), "which is not the pinned")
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

    # On purpose it trains - and the run's record says what it stands on.
    assert te.train("generation", fold=3, allow_noncanonical=True) == 0
    run_id = ctx.calls["train"]["run_id"]
    record = json.loads(
        (ec.TRAIN_OUTPUTS / run_id / "train_provenance.workspace.json").read_text()
    )
    assert record["freeze_date"] is None and record["canonical_freeze"] is False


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
            ):
                cf._refuses(call, "was keyed under query key version 1")
    finally:
        sidecar_path.write_text(original)


CHECKS = {
    "a held-out file is its own fold's": check_heldout_file_is_its_own_folds,
    "a fold of another repetition is another fold": (
        check_fold_of_another_repetition_is_another_fold
    ),
    "a held-out file is its training CSV's twin": (
        check_heldout_file_is_its_training_csvs_twin
    ),
    "a development tree is not the freeze": check_development_tree_is_not_the_freeze,
    "a relabelled export is another export": check_relabelled_export_is_another_export,
    "an assignment keyed another way is unusable": (
        check_assignment_keyed_another_way_is_unusable
    ),
}


def main() -> int:
    pooled, corpus = cf.synthetic_export()
    with cf.scratch_workspace(pooled, corpus) as (base, exports, folds_path):
        calls = cf.use_stand_in_tlmtc()
        stage(exports, folds_path)
        ctx = SimpleNamespace(
            calls=calls,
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
