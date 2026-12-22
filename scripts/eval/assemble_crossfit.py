#!/usr/bin/env python3
"""Assemble a task's K fold predictions into one cross-fitted prediction directory.

A cross-fit trains K models, each without one fold, and each predicts the fold it never
saw. Those K predictions are the only ones in which no item was scored by a model trained
on its query - but they sit in K directories, as populations `fold` and `corpus-fold`,
and nothing downstream reads those. This writes the two directories that ARE read:

  prediction_outputs/<task>-crossfit-rep<r>-s<seed>-c<config hash>-annotated/   from the K `fold` shares
  prediction_outputs/<task>-crossfit-rep<r>-s<seed>-c<config hash>-corpus/      from the K `corpus-fold` shares

One cross-fit is the K folds of ONE repetition of the folds: repetition 0, the primary
one, unless `--rep` names another. The folds of two repetitions are two partitions of the
same items, so shares are never taken across them.

in the layout of any other prediction directory - `predictions.csv`, `probabilities.csv`,
`pragmata_predict.meta.json` and `predict_provenance.workspace.json` - so that
`pragmata eval score --prediction-id` and this workspace's own readers take them as they
are. The record says `cross_fitted: true` and names the K runs; that field, and not the
directory name, is how a reader tells an assembled directory from a single model's
(ec.is_cross_fitted).

Nothing is predicted here and no number is changed: rows are copied, as text, from the
shares into the order of the staged population. What this adds is the checking. A
directory is written only if

- every fold has its share, found under the id of the run of this repetition at the
  committed configuration and the repetition's seed, and each directory is the share its
  name says;
- every share's record names the same cross-fit: this repetition of this assignment by
  hash, K, the export the assignment was built from, the seed and the
  training-configuration hash;
- the shares' files agree with one another in shape;
- every item of the staged population appears in exactly one share, and no share holds
  anything else;
- every item sits in the share of ITS fold in this repetition - worked out here from the
  assignment, not taken from what staging or prediction recorded - so each value comes
  from the one model that was trained without that item's query.

Usage:
  scripts/eval/assemble_crossfit.py <task>                        # both populations, repetition 0
  scripts/eval/assemble_crossfit.py <task> --rep 1                # another repetition's
  scripts/eval/assemble_crossfit.py <task> --population annotated
  scripts/eval/assemble_crossfit.py <task> --seed 7 --overwrite
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))

import eval_common as ec
import pandas as pd
import predict_evaluators as pe
import train_evaluators as te
import workspace as ws

# A whole population, and the fold population whose K shares make it up.
SHARE_POPULATION = {"annotated": "fold", "corpus": "corpus-fold"}
FILES = ("predictions.csv", "probabilities.csv")
RECORD = "predict_provenance.workspace.json"
# What every share's record must say about the run that predicted it, the fold apart.
SAME_CROSSFIT = ("rep", "k", "folds_sha256", "export_sha256", "seed", "config_sha256")


def _read(path: Path) -> pd.DataFrame:
    """A CSV as text, cell for cell: rows are moved here, never parsed and re-rendered."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _keys(frame: pd.DataFrame, task: str) -> list[tuple[str, ...]]:
    return list(frame[list(ec.ITEM_KEYS[task])].itertuples(index=False, name=None))


def _shown(path: Path) -> Path:
    return path.relative_to(ws.ROOT) if path.is_relative_to(ws.ROOT) else path


def crossfit(
    task: str, rep: int, seed: int | None, folds_path: Path
) -> SimpleNamespace:
    """The cross-fit a task's K fold runs of one repetition belong to, derived and not
    looked for.

    The run ids come from the repetition, the committed configuration and the seed
    (te.fold_run) - the repetition's own seed unless another is given - exactly as
    `eval-train FOLD=` and `eval-predict POPULATION=fold` derive them, so the shares of a
    run of another repetition, or one trained at another configuration, cannot be picked
    up by being present.
    """
    folds, assignment = ec.load_folds(folds_path, rep)
    k = int(assignment["k"])
    if seed is None:
        seed = ec.rep_seed(assignment, rep)
    runs = [te.fold_run(task, rep, fold, seed) for fold in range(k)]
    return SimpleNamespace(
        task=task,
        id=ec.crossfit_id(task, rep, runs[0].seed, runs[0].config_sha256),
        run_ids=[run.run_id for run in runs],
        folds=folds,
        folds_path=folds_path,
        identity={
            "rep": rep,
            "k": k,
            "folds_sha256": assignment["output_sha256"],
            "export_sha256": assignment.get("export_sha256"),
            "seed": runs[0].seed,
            "config_sha256": runs[0].config_sha256,
        },
    )


def load_shares(fit: SimpleNamespace, population: str) -> list[SimpleNamespace]:
    """The K share directories of one population, each checked against its own record."""
    share_population = SHARE_POPULATION[population]
    k = fit.identity["k"]
    directories = [
        ec.PREDICTION_OUTPUTS / f"{run_id}-{share_population}" for run_id in fit.run_ids
    ]
    absent = [
        fold
        for fold, directory in enumerate(directories)
        if not all((directory / name).is_file() for name in (*FILES, RECORD))
    ]
    if absent:
        lines = "\n".join(
            f"    make eval-predict TASK={fit.task} POPULATION={share_population} "
            f"FOLD={fold} REP={fit.identity['rep']} SEED={fit.identity['seed']}   # -> "
            f"{directories[fold].name}"
            for fold in absent
        )
        raise SystemExit(
            f"{fit.task}/{population}: {len(absent)} of {k} fold share(s) are missing, "
            f"so there is no cross-fitted prediction to assemble:\n{lines}\n"
            "  A share is looked for under the id of the run of this repetition, at "
            "the committed configuration\n  and this seed; one of another repetition, or "
            "predicted at another configuration, is another\n  cross-fit's."
        )

    shares = []
    for fold, (run_id, directory) in enumerate(zip(fit.run_ids, directories)):
        record = json.loads((directory / RECORD).read_text(encoding="utf-8"))
        said = {
            "task": record.get("task"),
            "population": record.get("population"),
            "prediction_id": record.get("prediction_id"),
            "evaluator_run_id": record.get("evaluator_run_id"),
        }
        named = {
            "task": fit.task,
            "population": share_population,
            "prediction_id": directory.name,
            "evaluator_run_id": run_id,
        }
        if said != named:
            differing = ", ".join(
                f"{key} {said[key]!r}" for key in named if said[key] != named[key]
            )
            raise SystemExit(
                f"{_shown(directory)} is not the share its name says: its record has "
                f"{differing}.\n  It was copied or renamed. Fold {fold}'s share is "
                f"whatever `make eval-predict TASK={fit.task}\n  POPULATION="
                f"{share_population} FOLD={fold} REP={fit.identity['rep']}` files, and "
                "nothing else."
            )
        held_out = record.get("evaluator_fold") or {}
        wanted = {"fold": fold, **{key: fit.identity[key] for key in SAME_CROSSFIT}}
        differing = [key for key in wanted if held_out.get(key) != wanted[key]]
        if differing:
            detail = "\n".join(
                f"    {key}: share {held_out.get(key)!r}, this cross-fit {wanted[key]!r}"
                for key in differing
            )
            raise SystemExit(
                f"{_shown(directory)} belongs to another cross-fit:\n{detail}\n"
                "  K shares are one cross-fit only if every one was predicted under the "
                "same repetition of the same\n  assignment, and the same export, seed and "
                "configuration. Predict this fold again, or rebuild the\n  others to "
                "match."
            )
        shares.append(
            SimpleNamespace(
                fold=fold,
                run_id=run_id,
                directory=directory,
                record=record,
                frames={name: _read(directory / name) for name in FILES},
            )
        )

    first = shares[0]
    for share in shares:
        columns = {name: list(share.frames[name].columns) for name in FILES}
        keys = {name: _keys(share.frames[name], fit.task) for name in FILES}
        if (
            columns != {name: list(first.frames[name].columns) for name in FILES}
            or keys["predictions.csv"] != keys["probabilities.csv"]
        ):
            raise SystemExit(
                f"{_shown(share.directory)} cannot be laid beside the other shares: its "
                "columns differ from\n  fold 0's, or its predictions.csv and "
                "probabilities.csv do not list the same items in the same order."
            )
    return shares


def record_folds(fit: SimpleNamespace, population: str, allow_noncanonical: bool):
    """record_uuid -> fold for every record of a staged population, from the assignment,
    in the cross-fit's repetition.

    Independent of the shares on purpose: it reads the assignment and the staged
    population, and nothing that staging a fold or predicting it wrote down.

    - `annotated`: the assignment lists every annotated record.
    - `corpus`: ec.corpus_fold_resolver's rule, which needs each record's query. The
      staged corpus keeps the query in its generation file only, and a record is one row
      there, so that file supplies it for all three tasks.
    """
    if population == "annotated":
        return dict(zip(fit.folds["record_uuid"], fit.folds["fold"].astype(int)))
    resolve, _fields = ec.corpus_fold_resolver(fit.folds_path, fit.identity["rep"])
    path, _sidecar = pe.staged_csv("generation", "corpus", None, allow_noncanonical)
    queries = _read(path)
    return {
        record_uuid: resolve(record_uuid, query)[0]
        for record_uuid, query in zip(queries["record_uuid"], queries["query"])
    }


def assemble(
    fit: SimpleNamespace, population: str, allow_noncanonical: bool
) -> SimpleNamespace:
    """Check one population's K shares against the staged population; return what to write."""
    task = fit.task
    staged_path, sidecar = pe.staged_csv(task, population, None, allow_noncanonical)
    # The annotated population is pooled from an export, and it has to be the export the
    # folds were dealt on: the same records under other labels are scored against those
    # labels later, by models fitted to the old ones.
    if (
        population == "annotated"
        and sidecar.get("export_sha256") != fit.identity["export_sha256"]
    ):
        raise SystemExit(
            f"{_shown(staged_path)} was staged from the export hashing to "
            f"{sidecar.get('export_sha256')},\n  and the fold assignment was built from "
            f"{fit.identity['export_sha256']}.\n  Restage the population from the "
            "assignment's export: `make eval-predict-inputs POPULATION=annotated`."
        )
    shares = load_shares(fit, population)

    wanted = _keys(_read(staged_path), task)
    held = [key for share in shares for key in _keys(share.frames[FILES[0]], task)]
    n_repeated = len(held) - len(set(held))
    n_absent = len(set(wanted) - set(held))
    n_foreign = len(set(held) - set(wanted))
    if n_repeated or n_absent or n_foreign:
        raise SystemExit(
            f"{task}/{population}: the {len(shares)} shares do not partition "
            f"{_shown(staged_path)} ({len(wanted)} items):\n"
            f"    {n_absent} item(s) of the population are in no share\n"
            f"    {n_foreign} item(s) in a share are not in the population\n"
            f"    {n_repeated} item(s) appear more than once\n"
            "  A cross-fitted prediction has every item exactly once. Restage and "
            "predict the folds from the\n  inputs the population was staged from."
        )

    fold_of = record_folds(fit, population, allow_noncanonical)
    misplaced = {
        share.fold: sum(
            fold_of.get(record_uuid) != share.fold
            for record_uuid in share.frames[FILES[0]]["record_uuid"]
        )
        for share in shares
    }
    if any(misplaced.values()):
        detail = ", ".join(f"fold {fold}: {n}" for fold, n in misplaced.items() if n)
        raise SystemExit(
            f"{task}/{population}: {sum(misplaced.values())} item(s) sit in the share "
            f"of a fold that is not theirs ({detail}).\n  Each was predicted by a run "
            "that did not hold its fold out, so by a model that may have been\n  "
            "trained on its query. Restage the folds from the current assignment and "
            "predict them again."
        )

    # Laid out in the staged population's own order, so the assembled files line up row
    # for row with the CSV a single model would have predicted.
    position = {key: at for at, key in enumerate(wanted)}
    frames = {}
    for name in FILES:
        joined = pd.concat([share.frames[name] for share in shares], ignore_index=True)
        order = sorted(
            range(len(joined)),
            key=[position[k] for k in _keys(joined, task)].__getitem__,
        )
        frames[name] = joined.iloc[order].reset_index(drop=True)
    return SimpleNamespace(
        population=population,
        staged_path=staged_path,
        sidecar=sidecar,
        shares=shares,
        frames=frames,
        directory=ec.PREDICTION_OUTPUTS / f"{fit.id}-{population}",
    )


def write(fit: SimpleNamespace, built: SimpleNamespace) -> Path:
    """File one assembled population as a prediction directory, whole or not at all."""
    _eval_api, Task, src_root = ec.pragmata_eval()
    from pragmata.core.eval.export import export_eval_meta
    from pragmata.core.schemas.eval_output import EvalPredictMeta

    final = built.directory
    partial = final.with_name(f".{final.name}.partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    for name, frame in built.frames.items():
        frame.to_csv(partial / name, index=False, encoding="utf-8")
    # pragmata's own record, written by pragmata's own writer: `eval score
    # --prediction-id` finds the directory through it and validates it strictly. Its
    # `run_id` names what produced the predictions, which here is the cross-fit.
    export_eval_meta(
        meta=EvalPredictMeta(
            run_id=fit.id,
            task=Task(fit.task),
            unlabeled_data_path=str(built.staged_path),
        ),
        path=partial / "pragmata_predict.meta.json",
    )
    labels = built.shares[0].record.get("evaluator_label_names")
    record = ws.provenance(
        script="scripts/eval/assemble_crossfit.py",
        inputs=[
            built.staged_path,
            *(share.directory / name for share in built.shares for name in FILES),
        ],
        pragmata_src=src_root,
        task=fit.task,
        population=built.population,
        # What a reader goes by. A single model's record has no such field.
        cross_fitted=True,
        evaluator_run_id=fit.id,
        evaluator_run_id_origin=(
            f"assembled from the {len(built.shares)} fold runs in fold_run_ids"
        ),
        fold_run_ids=fit.run_ids,
        **fit.identity,
        folds_csv=str(_shown(fit.folds_path.resolve())),
        prediction_id=final.name,
        prediction_dir=str(final.relative_to(ws.ROOT)),
        input_csv=str(built.staged_path.relative_to(ws.ROOT)),
        input_csv_sha256=ws.sha256_file(built.staged_path),
        input_provenance={
            key: built.sidecar.get(key)
            for key in (
                "freeze_date",
                "canonical_freeze",
                "exports",
                "export_sha256",
                "corpus_sources",
                "n_records_valid",
                "n_records_rejected",
                "grain",
                "n_rows",
            )
            if built.sidecar.get(key) is not None
        },
        shares=[
            {
                "fold": share.fold,
                "evaluator_run_id": share.run_id,
                "prediction_id": share.directory.name,
                "n_items": len(share.frames[FILES[0]]),
            }
            for share in built.shares
        ],
        evaluator_label_names=labels,
    )
    (partial / RECORD).write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if final.exists():
        shutil.rmtree(final)
    partial.rename(final)
    return final


def run(
    task: str,
    populations: tuple[str, ...] = tuple(SHARE_POPULATION),
    *,
    rep: int = 0,
    seed: int | None = None,
    folds_path: Path | None = None,
    overwrite: bool = False,
    allow_noncanonical: bool = False,
) -> list[Path]:
    """Assemble the named populations of one task, from the K folds of one repetition
    of the folds; return the directories written.

    Every population is checked before any is written, so a refusal leaves nothing
    half-assembled behind.
    """
    fit = crossfit(task, rep, seed, folds_path or ec.FOLDS_CSV)
    taken = [
        ec.PREDICTION_OUTPUTS / f"{fit.id}-{population}" for population in populations
    ]
    if not overwrite and any(directory.exists() for directory in taken):
        names = ", ".join(str(_shown(d)) for d in taken if d.exists())
        raise SystemExit(
            f"{names} already exist(s).\n  Pass --overwrite (make: OVERWRITE=1) to "
            "assemble again."
        )
    built = [
        assemble(fit, population, allow_noncanonical) for population in populations
    ]
    written = []
    for one in built:
        final = write(fit, one)
        print(
            f"SUCCESS: {final} ({len(one.frames[FILES[0]])} items from "
            f"{len(one.shares)} fold runs)"
        )
        written.append(final)
    return written


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("task", choices=ec.TASKS)
    ap.add_argument(
        "--population",
        choices=tuple(SHARE_POPULATION),
        help="Assemble one population only (default: annotated and corpus).",
    )
    ap.add_argument(
        "--rep",
        type=int,
        default=0,
        help="Which repetition of the folds to assemble (default: 0, the primary).",
    )
    ap.add_argument(
        "--seed",
        type=int,
        help="The seed of the fold runs to assemble (default: the repetition's own).",
    )
    ap.add_argument(
        "--folds",
        type=Path,
        default=ec.FOLDS_CSV,
        help="The fold assignment (default: the committed one).",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an assembled directory that already exists.",
    )
    ap.add_argument(
        "--allow-noncanonical",
        action="store_true",
        help=(
            "Use a population staged from a tree that is not the pinned freeze: "
            "development only."
        ),
    )
    args = ap.parse_args()
    run(
        args.task,
        (args.population,) if args.population else tuple(SHARE_POPULATION),
        rep=args.rep,
        seed=args.seed,
        folds_path=args.folds,
        overwrite=args.overwrite,
        allow_noncanonical=args.allow_noncanonical,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
