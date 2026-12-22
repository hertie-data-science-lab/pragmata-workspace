#!/usr/bin/env python3
"""Checks for the cross-fit assembler and for how the scorer finds its output.

  PRAGMATA_EVAL_SRC=<pragmata checkout>/src .venv/bin/python tests/eval/check_crossfit.py

A whole generated cross-fit - all K folds of all three tasks, staged, trained and
predicted through the real scripts up to a stand-in for tlmtc - is assembled into the two
cross-fitted prediction directories per task, and those are checked item by item: every
value has to come from the run that was trained without that item's fold. The stand-in
writes the predicting run's id into each row, so the claim is read off the assembled file
and compared with a fold worked out here, from the assignment and the corpus source. One
task is cross-fitted in a second repetition of the folds as well, to show the two are
assembled, found and scored apart.

The rest are cases the assembler or the scorer must REFUSE. As in `check_fold_guards.py`,
each names the mutation it kills - the weakening of the guarded code under which it goes
red:

| Check | Mutation it kills |
|---|---|
| a single model is not the cross-fit | `discover_predictions` filters on the population and not on `cross_fitted`, or accepts a named directory of the other kind |
| a missing share is no cross-fit | `load_shares` assembles the shares that are there; `run` writes a population before every one has been checked |
| a copied share is not its fold's | `load_shares` does not compare a share's record with the directory it is in |
| shares of different cross-fits do not mix | `load_shares` drops the fold, or any one of `SAME_CROSSFIT` - the repetition among them - from what it compares |
| repetitions are assembled and found apart | `crossfit` derives repetition 0's runs whatever is asked; `record_folds` resolves the corpus in repetition 0; `discover_predictions` does not filter on the repetition, or accepts a named cross-fit of another one |
| the shares have one shape | `load_shares` skips the column comparison, or the predictions/probabilities one |
| the shares partition the population | `assemble` skips the count of absent, foreign and repeated items |
| every item is in its own fold's share | `assemble` skips the per-item fold comparison - the shares still partition the population |
| the annotated population is the assignment's export | `assemble` does not compare the staged population's `export_sha256` |
| an assembled directory is not replaced unasked | `run` ignores an existing directory without `--overwrite` |
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))
sys.path.insert(0, str(ROOT / "tests" / "eval"))

import assemble_crossfit as ac
import check_folds as cf
import eval_common as ec
import pandas as pd
import predict_evaluators as pe
import score_synthetic_predictions as ss
import train_evaluators as te
import workspace as ws

MARK = "predicted_by"  # the column the stand-in writes the predicting run's id into


def mark_predictions() -> None:
    """Have the stand-in tlmtc sign every row it "predicts" with its run id."""
    module = sys.modules["tlmtc"]
    plain = module.predict_tlmtc

    def predict_tlmtc(unlabeled_data, *, work_dir, run_id, **kwargs):
        return plain(
            unlabeled_data.assign(**{MARK: run_id}),
            work_dir=work_dir,
            run_id=run_id,
            **kwargs,
        )

    module.predict_tlmtc = predict_tlmtc


OTHER_REP = 1  # the second repetition, cross-fitted for generation only


def build_crossfit(exports: Path, corpus_dir: Path, folds_path: Path) -> None:
    """All K folds of every task, staged, trained and predicted; generation's K folds of
    a second repetition as well; and one single model."""
    for rep in (0, OTHER_REP):
        for fold in range(cf.K):
            assert te.combine_fold(exports, fold, folds_path, rep=rep) == 0
            assert pe.stage_annotated(exports, fold, folds_path, rep=rep) == 0
            assert pe.stage_corpus(corpus_dir, fold, folds_path, rep=rep) == 0
    assert te.combine(exports) == 0
    assert pe.stage_annotated(exports) == 0
    assert pe.stage_corpus(corpus_dir) == 0
    for task, rep in (*((task, 0) for task in ec.TASKS), ("generation", OTHER_REP)):
        for fold in range(cf.K):
            assert te.train(task, fold=fold, rep=rep) == 0
            for population in pe.FOLD_POPULATIONS:
                pe.predict(task, population, fold=fold, rep=rep, use_cpu=True)
    assert te.train("generation") == 0
    for population in ("annotated", "corpus"):
        pe.predict("generation", population, use_cpu=True)


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _share(ctx, task: str, population: str, fold: int, rep: int = 0) -> Path:
    fit = ac.crossfit(task, rep, None, ctx.folds_path)
    return ec.PREDICTION_OUTPUTS / (
        f"{fit.run_ids[fold]}-{ac.SHARE_POPULATION[population]}"
    )


@contextlib.contextmanager
def restored(*directories: Path):
    """Let a check damage prediction directories; put them back afterwards."""
    kept = []
    for directory in directories:
        copy = directory.with_name(f"{directory.name}.kept")
        shutil.copytree(directory, copy)
        kept.append((directory, copy))
    try:
        yield
    finally:
        for directory, copy in kept:
            shutil.rmtree(directory, ignore_errors=True)
            copy.rename(directory)


@contextlib.contextmanager
def elsewhere(*paths: Path):
    """Take directories off this "machine" for the duration: renamed, then put back."""
    moved = [(path, path.with_name(f"{path.name}.elsewhere")) for path in paths]
    for path, parked in moved:
        path.rename(parked)
    try:
        yield
    finally:
        for path, parked in moved:
            parked.rename(path)


def _rewrite(share: Path, change, names=ac.FILES) -> None:
    for name in names:
        change(_read(share / name)).to_csv(share / name, index=False)


def _assembled(task: str, rep: int = 0) -> list[Path]:
    return sorted(
        d
        for d in ec.PREDICTION_OUTPUTS.glob(f"{task}-crossfit-rep{rep}-*")
        if d.suffix != ".kept"
    )


def _fold_of(ctx, rep: int):
    """(population, assembled row) -> the fold that item is in, in one repetition:
    worked out here from the assignment and the corpus' own source."""
    folds = ec.load_folds(ctx.folds_path, rep)[0]
    seed = ec.rep_seed(ec.load_folds(ctx.folds_path)[1], rep)
    record_fold = dict(zip(folds["record_uuid"], folds["fold"]))
    query_fold = dict(zip(folds["query_key"], folds["fold"]))
    # Which query each staged corpus row answers, by query_id.
    query_of = {
        record["query_id"]: record["query"]
        for path in sorted((ctx.base / "corpus").glob(f"*{ec.CURATED_SUFFIX}"))
        for record in ws.read_jsonl(path)
    }

    def fold_of(population: str, row: pd.Series) -> int:
        if population == "annotated":
            return int(record_fold[row["record_uuid"]])
        key = ec.query_key(query_of[row["query_id"]])
        dealt = hashlib.sha256(f"{seed}\t{key}".encode()).hexdigest()
        return int(query_fold.get(key, int(dealt, 16) % cf.K))

    return fold_of


def check_single_model_is_not_the_crossfit(ctx) -> None:
    # Nothing assembled yet: generation has one evaluator's prediction of each whole
    # population, and K shares of each. None of that is a cross-fitted prediction.
    for population in ("annotated", "corpus"):
        cf._refuses(
            lambda population=population: ss.discover_predictions(population, []),
            "no cross-fitted prediction directory",
        )
        single = ss.discover_predictions(population, [], cross_fitted=False)
        assert set(single) == {"generation"}
        name = single["generation"]["dir"].name
        assert name == f"{ctx.single}-{population}"
        # Naming it does not make it one either.
        cf._refuses(
            lambda population=population, name=name: ss.discover_predictions(
                population, [name]
            ),
            "is a single-model prediction",
        )


def check_assembled_prediction_is_whole_and_cross_fitted(ctx) -> None:
    fold_of = _fold_of(ctx, 0)
    _eval_api, Task, _src = ec.pragmata_eval()
    from pragmata.core.paths.eval_paths import resolve_eval_score_input
    from pragmata.core.paths.paths import WorkspacePaths

    for task in ec.TASKS:
        fit = ac.crossfit(task, 0, None, ctx.folds_path)
        assert fit.id == (
            f"{task}-crossfit-rep0-s42-c{fit.identity['config_sha256'][:8]}"
        )
        # Assembled as on the CPU box: the K shares were pulled there and the whole
        # populations staged there, but the runs' checkpoints, the staged training
        # inputs and the staged fold inputs never left the GPU host.
        fold_inputs = [
            pe._population_dir(population, fold, rep)
            for population in pe.FOLD_POPULATIONS
            for fold in range(cf.K)
            for rep in (0, OTHER_REP)
        ]
        with elsewhere(ec.TRAIN_OUTPUTS, te.TRAINING_INPUTS, *fold_inputs):
            written = ac.run(task, folds_path=ctx.folds_path)
        assert [d.name for d in written] == [f"{fit.id}-annotated", f"{fit.id}-corpus"]
        keys = list(ec.ITEM_KEYS[task])
        for population, final in zip(("annotated", "corpus"), written):
            staged = _read(pe.staged_csv(task, population)[0])
            shares = [_share(ctx, task, population, fold) for fold in range(cf.K)]
            for name in ac.FILES:
                frame = _read(final / name)
                # The staged population, item for item and in its order.
                assert frame[keys].values.tolist() == staged[keys].values.tolist()
                # Every row as its share has it: copied, cell for cell.
                parts = pd.concat([_read(share / name) for share in shares])
                assert list(frame.columns) == list(parts.columns)
                assert set(frame.itertuples(index=False, name=None)) == set(
                    parts.itertuples(index=False, name=None)
                )
                # And every value from the run trained without that item's fold.
                for _, row in frame.iterrows():
                    assert row[MARK] == fit.run_ids[fold_of(population, row)], row
            assert frame[MARK].nunique() == cf.K

            record = json.loads((final / ac.RECORD).read_text())
            assert ec.is_cross_fitted(record)
            assert record["task"] == task and record["population"] == population
            assert record["prediction_id"] == final.name
            assert record["evaluator_run_id"] == fit.id
            assert record["fold_run_ids"] == fit.run_ids
            assert record["k"] == cf.K and record["seed"] == 42 and record["rep"] == 0
            assert record["folds_sha256"] == ws.sha256_file(ctx.folds_path)
            assert [s["fold"] for s in record["shares"]] == list(range(cf.K))
            assert sum(s["n_items"] for s in record["shares"]) == len(staged)

            # pragmata's own resolver for `eval score --prediction-id` takes it.
            found = resolve_eval_score_input(
                workspace=WorkspacePaths.from_base_dir(ws.DATA_DIR),
                task=Task(task),
                prediction_id=final.name,
            )
            assert found.input_csv == final / "predictions.csv"
            assert found.source.kind == "model_prediction"

    # The scorer now finds the cross-fitted directories, and only those: generation's
    # single-model predictions of the same populations are still on disk.
    for population in ("annotated", "corpus"):
        found = ss.discover_predictions(population, [])
        assert set(found) == set(ec.TASKS)
        for task in ec.TASKS:
            assert ec.is_cross_fitted(found[task]["record"])
            assert found[task]["dir"] in _assembled(task)
        single = ss.discover_predictions(population, [], cross_fitted=False)
        assert single["generation"]["dir"].name == f"{ctx.single}-{population}"
        # A cross-fitted directory is not a single model's when one is asked for.
        cf._refuses(
            lambda found=found, population=population: ss.discover_predictions(
                population, [found["generation"]["dir"].name], cross_fitted=False
            ),
            "is a cross-fitted prediction",
        )


def check_missing_share_is_no_crossfit(ctx) -> None:
    share = _share(ctx, "grounding", "corpus", 3)
    with restored(share, *_assembled("grounding")):
        for directory in _assembled("grounding"):
            shutil.rmtree(directory)
        shutil.rmtree(share)
        # The annotated shares are all there. Nothing is written all the same.
        cf._refuses(
            lambda: ac.run("grounding", folds_path=ctx.folds_path),
            "1 of 5 fold share(s) are missing",
        )
        assert not _assembled("grounding")


def check_copied_share_is_not_its_folds(ctx) -> None:
    one, two = (_share(ctx, "generation", "annotated", fold) for fold in (1, 2))
    with restored(one):
        shutil.rmtree(one)
        shutil.copytree(two, one)
        cf._refuses(
            lambda: ac.run(
                "generation", ("annotated",), folds_path=ctx.folds_path, overwrite=True
            ),
            "is not the share its name says",
        )


def check_shares_of_different_crossfits_do_not_mix(ctx) -> None:
    share = _share(ctx, "generation", "annotated", 2)
    record_path = share / ac.RECORD
    original = record_path.read_text()
    try:
        # Listed here and not read from the assembler, so that a key dropped from its
        # comparison is a case this check still sets up.
        for key in (
            "fold",
            "rep",
            "k",
            "folds_sha256",
            "export_sha256",
            "seed",
            "config_sha256",
        ):
            record = json.loads(original)
            value = record["evaluator_fold"][key]
            record["evaluator_fold"][key] = (
                value + 1 if isinstance(value, int) else f"another-{value}"
            )
            record_path.write_text(json.dumps(record))
            cf._refuses(
                lambda: ac.run(
                    "generation",
                    ("annotated",),
                    folds_path=ctx.folds_path,
                    overwrite=True,
                ),
                f"belongs to another cross-fit:\n    {key}:",
            )
    finally:
        record_path.write_text(original)


def check_repetitions_are_assembled_and_found_apart(ctx) -> None:
    # Generation was cross-fitted twice over, in repetitions 0 and 1. Repetition 0 is
    # assembled. Repetition 1's shares are all on disk beside it.
    primary = ac.crossfit("generation", 0, None, ctx.folds_path)
    other = ac.crossfit("generation", OTHER_REP, None, ctx.folds_path)
    assert other.id == (
        f"generation-crossfit-rep1-s43-c{primary.identity['config_sha256'][:8]}"
    )
    assert other.identity["seed"] == cf.SEED + OTHER_REP
    assert not set(other.run_ids) & set(primary.run_ids)
    before = {d: (d / ac.RECORD).read_text() for d in _assembled("generation")}

    written = ac.run("generation", rep=OTHER_REP, folds_path=ctx.folds_path)
    assert [d.name for d in written] == [f"{other.id}-annotated", f"{other.id}-corpus"]
    # The primary repetition's directories are untouched...
    assert {d: (d / ac.RECORD).read_text() for d in before} == before
    # ...and every value of the new ones comes from a run of repetition 1, the one
    # trained without that item's fold IN REPETITION 1 - for the corpus too, whose
    # never-annotated records are dealt afresh by that repetition's seed.
    fold_of = _fold_of(ctx, OTHER_REP)
    moved = 0
    for population, final in zip(("annotated", "corpus"), written):
        frame = _read(final / "predictions.csv")
        for _, row in frame.iterrows():
            assert row[MARK] == other.run_ids[fold_of(population, row)], row
        ours = _read(
            _assembled("generation")[("annotated", "corpus").index(population)]
            / "predictions.csv"
        )
        assert frame["record_uuid"].tolist() == ours["record_uuid"].tolist()
        moved += sum(
            a.rsplit("-fold", 1)[1][0] != b.rsplit("-fold", 1)[1][0]
            for a, b in zip(frame[MARK], ours[MARK])
        )
        record = json.loads((final / ac.RECORD).read_text())
        assert ec.is_cross_fitted(record) and record["rep"] == OTHER_REP
        assert record["seed"] == cf.SEED + OTHER_REP
        assert record["fold_run_ids"] == other.run_ids
    assert moved  # the two repetitions really are different partitions

    # Two cross-fitted predictions of each population now exist for generation. The
    # scorer still finds exactly one: the primary repetition's, unless another is named.
    for population in ("annotated", "corpus"):
        found = ss.discover_predictions(population, [])
        assert found["generation"]["dir"].name == f"{primary.id}-{population}"
        of_other = ss.discover_predictions(population, [], rep=OTHER_REP)
        assert set(of_other) == {"generation"}
        assert of_other["generation"]["dir"].name == f"{other.id}-{population}"
        # Naming the other repetition's directory does not make it the primary one.
        cf._refuses(
            lambda population=population: ss.discover_predictions(
                population, [f"{other.id}-{population}"]
            ),
            "is the cross-fit of repetition 1 of the folds, and repetition 0 was",
        )
        cf._refuses(
            lambda population=population: ss.discover_predictions(
                population, [], rep=OTHER_REP + 1
            ),
            f"repetition {OTHER_REP + 1} of the folds",
        )

    # A share of repetition 1 cannot stand in for repetition 0's: its record says which
    # repetition its run held out, and the items in it are another fold's.
    ours, theirs = (
        _share(ctx, "generation", "annotated", 2, rep) for rep in (0, OTHER_REP)
    )
    with restored(ours):
        for name in ac.FILES:
            shutil.copyfile(theirs / name, ours / name)
        cf._refuses(
            lambda: ac.run(
                "generation", ("annotated",), folds_path=ctx.folds_path, overwrite=True
            ),
            "do not partition",
        )


def check_shares_have_one_shape(ctx) -> None:
    share = _share(ctx, "generation", "corpus", 4)

    def refused() -> None:
        cf._refuses(
            lambda: ac.run(
                "generation", ("corpus",), folds_path=ctx.folds_path, overwrite=True
            ),
            "cannot be laid beside the other shares",
        )

    with restored(share):
        _rewrite(share, lambda frame: frame.iloc[1:], names=("probabilities.csv",))
        refused()
    with restored(share):
        _rewrite(share, lambda frame: frame.assign(extra="x"))
        refused()


def check_shares_partition_the_population(ctx) -> None:
    share = _share(ctx, "retrieval", "annotated", 0)

    def refused(fragment: str) -> None:
        cf._refuses(
            lambda: ac.run(
                "retrieval", ("annotated",), folds_path=ctx.folds_path, overwrite=True
            ),
            fragment,
        )

    with restored(share):
        _rewrite(share, lambda frame: frame.iloc[1:])
        refused("1 item(s) of the population are in no share")
    with restored(share):
        _rewrite(share, lambda frame: pd.concat([frame, frame.iloc[:1]]))
        refused("1 item(s) appear more than once")
    with restored(share):

        def renamed(frame: pd.DataFrame) -> pd.DataFrame:
            frame = frame.copy()
            frame.loc[frame.index[0], "chunk_id"] = "no-such-chunk"
            return frame

        _rewrite(share, renamed)
        refused("1 item(s) in a share are not in the population")


def check_every_item_is_in_its_own_folds_share(ctx) -> None:
    # One item of fold 1 and one of fold 2 change places, in both files of both shares.
    # Every item is still there exactly once, and both records still say what they said.
    for task, population in (("retrieval", "annotated"), ("grounding", "corpus")):
        one, two = (_share(ctx, task, population, fold) for fold in (1, 2))
        with restored(one, two):
            for name in ac.FILES:
                first, second = _read(one / name), _read(two / name)
                pd.concat([second.iloc[:1], first.iloc[1:]]).to_csv(
                    one / name, index=False
                )
                pd.concat([first.iloc[:1], second.iloc[1:]]).to_csv(
                    two / name, index=False
                )
            cf._refuses(
                lambda task=task, population=population: ac.run(
                    task, (population,), folds_path=ctx.folds_path, overwrite=True
                ),
                "2 item(s) sit in the share of a fold that is not theirs "
                "(fold 1: 1, fold 2: 1)",
            )


def check_annotated_population_is_the_assignments_export(ctx) -> None:
    # The same records, one label changed, staged as the annotated population. The labels
    # are not in a prediction, so every item check passes - and the human labels these
    # predictions would be scored against are not the ones the fold models learned from.
    relabelled = ctx.base / "relabelled-exports"
    shutil.copytree(ctx.exports, relabelled)
    path = relabelled / "alpha" / "generation.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "helpful"] = not bool(frame.loc[0, "helpful"])
    frame.to_csv(path, index=False)
    assert pe.stage_annotated(relabelled) == 0
    try:
        cf._refuses(
            lambda: ac.run(
                "generation",
                ("annotated",),
                folds_path=ctx.folds_path,
                overwrite=True,
                allow_noncanonical=True,
            ),
            "was staged from the export hashing to",
        )
    finally:
        assert pe.stage_annotated(ctx.exports) == 0


def check_assembled_directory_is_not_replaced_unasked(ctx) -> None:
    before = {d: (d / ac.RECORD).read_text() for d in _assembled("generation")}
    assert len(before) == 2
    cf._refuses(
        lambda: ac.run("generation", folds_path=ctx.folds_path), "already exist(s)"
    )
    assert {d: (d / ac.RECORD).read_text() for d in before} == before
    # Asked, it is assembled again from the same shares.
    assert ac.run("generation", folds_path=ctx.folds_path, overwrite=True)


CHECKS = {
    "a single model is not the cross-fit": check_single_model_is_not_the_crossfit,
    "an assembled prediction is whole and cross-fitted": (
        check_assembled_prediction_is_whole_and_cross_fitted
    ),
    "a missing share is no cross-fit": check_missing_share_is_no_crossfit,
    "a copied share is not its fold's": check_copied_share_is_not_its_folds,
    "shares of different cross-fits do not mix": (
        check_shares_of_different_crossfits_do_not_mix
    ),
    "repetitions are assembled and found apart": (
        check_repetitions_are_assembled_and_found_apart
    ),
    "the shares have one shape": check_shares_have_one_shape,
    "the shares partition the population": check_shares_partition_the_population,
    "every item is in its own fold's share": (
        check_every_item_is_in_its_own_folds_share
    ),
    "the annotated population is the assignment's export": (
        check_annotated_population_is_the_assignments_export
    ),
    "an assembled directory is not replaced unasked": (
        check_assembled_directory_is_not_replaced_unasked
    ),
}


def main() -> int:
    pooled, corpus = cf.synthetic_export()
    with cf.scratch_workspace(pooled, corpus) as (base, exports, folds_path):
        calls = cf.use_stand_in_tlmtc()
        mark_predictions()
        build_crossfit(exports, base / "corpus", folds_path)
        ctx = SimpleNamespace(
            base=base,
            exports=exports,
            folds_path=folds_path,
            single=calls["single"][-1],
        )
        for name, check in CHECKS.items():
            check(ctx)
            print(f"ok  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
