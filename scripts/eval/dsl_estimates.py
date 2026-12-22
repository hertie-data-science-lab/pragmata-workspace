#!/usr/bin/env python3
"""Corpus metrics corrected for evaluator error: human labels on a sample, automated on all.

Columns and caveats are defined in `docs/data-dictionary.md` (`dsl_metric_estimates.csv`,
`dsl_balance.csv`); what the numbers mean is in `docs/synthetic-evaluators.md`.

`eval_metric_estimates.csv` scores the human labels, which cover part of the curated corpus.
`synthetic_metric_estimates.corpus.csv` scores an evaluator's labels, which cover all of it
and are wrong by an unknown amount. This script combines the two by design-based supervised
learning (DSL; Egami, Hinck, Stewart and Wei, NeurIPS 2023): a prediction of every record's
human value from its automated one, fitted on the labelled records of the other folds, plus
a correction estimated from the records that have a human value. For each metric it writes
the human-only, the automated-only and the corrected estimate side by side, with what the
automated labels were worth (`ess_gain`).

It is the paper's estimator under an ASSUMED labelling mechanism. The paper's guarantee
needs the probability that a record was labelled to be known, because the researcher set
it. Here nobody set it: labelling is assumed random within programme x task, and the
probability is taken to be the labelled share of the programme. For retrieval, where a
record is labelled only if its whole panel was annotated, the file also carries the
corrected estimate under a second assumption - random within programme x panel-size half -
so that a reader sees how far it moves.

The estimator is `dsl_estimator.py`, which knows nothing about files. This script is the
adapters around it: it builds one units table per task - unit = record (`record_uuid`: a
query-response pair, or for retrieval a query with its panel), stratum = programme - from
the frozen export (the human side) and a `corpus` prediction directory (the automated
side), joined on `record_uuid`. Per-record metric values come from pragmata's own functions
at the eval pin, for both sides.

Only programmes with at least `--min-labelled` labelled records for the task are corrected.
Every row is computed on those programmes alone - human-only, automated-only and corrected
alike - and counts what that left out (`n_uncorrected`); a programme below the cutoff keeps
its row, with the automated-only estimate and nothing else.

What is estimated is the metric in the population the corpus was drawn from - records like
these - not over the corpus as a fixed list, for which the intervals are conservative.

It is surrogate-agnostic: any directory under data/eval/prediction_outputs/ that holds a
`predictions.csv` and a `predict_provenance.workspace.json` naming its task and the `corpus`
population is treated alike, whether a fine-tuned evaluator or an LLM judge wrote it. Each
one given is estimated separately and identified on its rows by `prediction_id`.

Two conditions the numbers rest on and this script cannot check. Labelling was random within
programme x task: the balance CSV can contradict that, not confirm it. And every record's
automated value, labelled or not, came from a model that did not see that record's human
labels AND was produced the same way for all: the records split into folds, each fold
predicted by the model trained without it. Out-of-fold values for the labelled records with
one full model for the rest do not meet it. Where the automated values were made that way,
pass the same partition as `--folds`, so that the prediction fitted here is cross-fitted on
the folds the evaluator was; otherwise the script draws its own, seeded.

Usage:
  scripts/eval/dsl_estimates.py                                # every corpus prediction
  scripts/eval/dsl_estimates.py --prediction-id <dir> [...]    # pin them explicitly
  scripts/eval/dsl_estimates.py --exclude <ids.txt>            # e.g. few-shot examples
  scripts/eval/dsl_estimates.py --min-labelled 1               # correct every programme
  scripts/eval/dsl_estimates.py --folds <folds.csv>            # record_uuid, fold
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))

import dsl_estimator as dsl
import eval_common as ec
import predict_evaluators as predict
import score_human_annotations as human
import workspace as ws
from dsl_estimator import Estimand

# The one population DSL is defined on here: every curated query-response item, of which the
# annotated ones are the labelled sample.
POPULATION = "corpus"

# Shared with synthetic_metric_estimates.*.csv: the surrogate does not predict a label the
# metric reads, so there is neither an automated-only nor a corrected estimate to write.
STATUS_LABELS_INCOMPLETE = "evaluator_labels_incomplete"

# The one metric that is a conditional rate: fabricated sources among the answers that cite
# one. pragmata has no name-to-function table for it - build_score_report wires the field to
# grouping.conditional_fabrication_units by hand - so the name is carried here.
CONDITIONAL_METRIC = "conditional_fabrication_rate"

# A programme with fewer labelled records than this, for a task, is left out of the corrected
# population and reported automated-only: a correction resting on a handful of human values
# has an interval that does not mean what it says. Where the number comes from, and what it
# does not buy for a metric near 0 or 1, is tests/eval/sweep_dsl_min_labelled.py, which
# asserts that the value here is still the one its simulation picks.
MIN_LABELLED = 30

# The sensitivity specification for retrieval: pi by programme x panel-size half. A
# programme is split at its median panel size only if each half then holds this many labelled
# records; otherwise it keeps the one pi of the main specification, so no cell is ever empty.
MIN_CELL_LABELLED = 10
PANEL_CELL = "panel_size_cell"

# Columns of the breakdowns. `programme` is also the stratum.
SUBGROUPS = ("programme", "intent", "language")

ESTIMATE_COLUMNS = [
    "task",
    "metric",
    "subgroup",
    "level",
    "n_population",
    "n_labelled",
    "n_uncorrected",
    "human_only",
    "human_only_se",
    "human_only_ci_low",
    "human_only_ci_high",
    "automated_only",
    "automated_only_se",
    "automated_only_ci_low",
    "automated_only_ci_high",
    "dsl",
    "dsl_se",
    "dsl_ci_low",
    "dsl_ci_high",
    "dsl_pi_panel_size",
    "dsl_pi_panel_size_se",
    "ess_gain",
    "ci_level",
    "min_labelled",
    "source_labels",
    "evaluator_run_id",
    "prediction_id",
    "population",
    "status",
]

BALANCE_COLUMNS = [
    "task",
    "programme",
    "variable",
    "variable_kind",
    "n_labelled",
    "n_unlabelled",
    "mean_labelled",
    "mean_unlabelled",
    "smd",
    "smd_se",
    "p_value",
    "evaluator_run_id",
    "prediction_id",
    "population",
    "status",
]


def load_pragmata() -> SimpleNamespace:
    """The eval-pin pieces both sides are scored with, and the source tree they came from."""
    _eval_api, Task, src_root = ec.pragmata_eval()
    from pragmata.core.eval import grouping, metrics
    from pragmata.core.eval.imports import import_eval_score_frame
    from pragmata.core.schemas.eval_output import ScoreInputSource

    return SimpleNamespace(
        Task=Task,
        grouping=grouping,
        metrics=metrics,
        import_eval_score_frame=import_eval_score_frame,
        ScoreInputSource=ScoreInputSource,
        src_root=src_root,
    )


def task_metrics(task: str) -> list[str]:
    """The metrics of a task - the rows `eval_metric_estimates.csv` has for it."""
    return [
        metric
        for metric, labels in human.METRIC_LABELS.items()
        if any(label in ec.LABELS[task] for label in labels)
    ]


def metric_values(frame: pd.DataFrame, task: str, pg: SimpleNamespace) -> pd.DataFrame:
    """Per-query metric values, indexed by `record_uuid`, for the metrics the frame can supply.

    `frame` has one row per item and whichever of the task's label columns its source
    carries. The same function serves the human and the automated side, so a metric means the
    same thing on both. No formula is restated: retrieval goes through pragmata's
    `retrieval_per_query_values`; a grounding or generation rate is the label column that
    pragmata's own metric-to-label map names; the conditional rate asks pragmata's
    `fabricated_among_cited` about one query at a time, which returns nothing for a query
    outside the denominator and its fabrication flag otherwise.

    A metric whose labels are not all present has no column - the caller flags it. Retrieval
    is all or nothing, because pragmata's function reads the three labels together.
    """
    present = set(frame.columns)
    if task == "retrieval":
        queries = frame["record_uuid"].drop_duplicates().to_numpy()
        if not set(ec.LABELS[task]) <= present:
            return pd.DataFrame(index=queries)
        # One list entry per query, in first-appearance order - which is the order
        # drop_duplicates() keeps, so the two line up.
        return pd.DataFrame(
            pg.grouping.retrieval_per_query_values(frame), index=queries
        )

    label_map = (
        pg.grouping.GROUNDING_METRIC_LABELS
        if task == "grounding"
        else pg.grouping.GENERATION_METRIC_LABELS
    )
    values = pd.DataFrame(index=frame["record_uuid"].to_numpy())
    for metric, label in label_map.items():
        if label in present:
            values[metric] = frame[label].to_numpy(dtype=float)
    if set(human.METRIC_LABELS[CONDITIONAL_METRIC]) <= present:
        cited = frame["source_cited"].to_numpy()
        fabricated = frame["fabricated_source"].to_numpy()
        flags = [
            pg.metrics.fabricated_among_cited(cited[i : i + 1], fabricated[i : i + 1])
            for i in range(len(frame))
        ]
        values[f"{CONDITIONAL_METRIC}:num"] = [float(f.sum()) for f in flags]
        values[f"{CONDITIONAL_METRIC}:den"] = [float(len(f)) for f in flags]
    return values


# --- the human side: the frozen export ---------------------------------------------------


def human_values(
    exports: Path, task: str, pg: SimpleNamespace, predictions: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """Per-record human metric values for every record the export can supply one for.

    Submitted responses, read through pragmata's own score ingestion, which consolidates a
    record's responses by majority and - for retrieval - keeps only the records whose whole
    panel was annotated. So an item with one annotator enters on that annotator's labels, a
    calibration item on the majority of its annotators', and a retrieval record with a
    partly annotated panel has no human value at all: it stays in the population as an
    unlabelled unit.

    Two things are settled against `predictions`, because the export cannot settle them.

    Which programme a record belongs to. The same pair can be curated into two programmes
    and then turns up in both exports, while the prediction stages it under one - its
    stratum. Only that programme's export speaks for it: "labelled" has to mean labelled by
    the process that was random within the stratum, and two programmes' half-annotated
    panels must not add up to a whole one. Responses in another programme's export are
    left out and counted.

    Whether a retrieval panel is whole. pragmata checks a panel against the size its export
    rows record, and cannot where that is the -1 written before the metadata backfill. The
    prediction carries every chunk of every record, so a human panel that is not exactly
    those chunks is left out and counted.

    The ingestion reads a path, so the rows go through a temporary file that is removed
    again - they carry annotator ids and have no reason to outlive the call.
    """
    home = predictions.drop_duplicates("record_uuid").set_index("record_uuid")[
        "source_domain"
    ]
    counts = {
        "n_annotated_in_other_programme": 0,
        "n_annotated_only_in_other_programme": 0,
        "n_panels_not_matching_prediction": 0,
    }
    frames, elsewhere = [], set()
    for programme in ec.programmes(exports):
        frame = ec.submitted(ec.read_task(exports, programme, task))
        if frame.empty:
            continue
        staged_under = frame["record_uuid"].map(home)
        foreign = staged_under.notna() & (staged_under != programme)
        elsewhere |= set(frame.loc[foreign, "record_uuid"])
        frames.append(frame[~foreign])
    frames = [frame for frame in frames if not frame.empty]
    kept = set().union(*(set(frame["record_uuid"]) for frame in frames))
    counts["n_annotated_in_other_programme"] = len(elsewhere)
    counts["n_annotated_only_in_other_programme"] = len(elsewhere - kept)
    if elsewhere and not kept & set(home.index):
        raise SystemExit(
            f"{task}: no predicted record has a response in the export of the programme "
            "its prediction names.\n  The predictions' source_domain values and the "
            f"programme directories under {exports} do not name the same things."
        )
    if not frames:
        return pd.DataFrame(), counts
    with tempfile.TemporaryDirectory() as scratch:
        pooled = Path(scratch) / f"{task}.csv"
        pd.concat(frames, ignore_index=True).to_csv(
            pooled, index=False, encoding="utf-8"
        )
        try:
            items, _n_skipped = pg.import_eval_score_frame(
                path=pooled,
                task=pg.Task(task),
                source=pg.ScoreInputSource(
                    kind="direct_path", ref=str(pooled), resolved_path=str(pooled)
                ),
                skip_incomplete_panels=True,
            )
        except ValueError as exc:
            raise SystemExit(
                f"{task}: pragmata's score ingestion rejected the pooled export from "
                f"{exports}:\n  {exc}"
            ) from exc
    if task == "retrieval":
        predicted = predictions.groupby("record_uuid")["chunk_id"].agg(frozenset)
        annotated = items.groupby("record_uuid")["chunk_id"].agg(frozenset)
        both = annotated.index.intersection(predicted.index)
        partial = both[annotated[both] != predicted[both]]
        counts["n_panels_not_matching_prediction"] = len(partial)
        items = items[~items["record_uuid"].isin(partial)]
    return metric_values(items, task, pg), counts


# --- the automated side: a corpus prediction directory -----------------------------------


def discover_predictions(explicit: list[str]) -> list[tuple[Path, dict]]:
    """The prediction directories to estimate from, each with its workspace record.

    Every `corpus` prediction on disk by default, or exactly the directories named. Unlike
    the synthetic scorer, several per task are welcome: each surrogate gets its own rows
    rather than one being chosen. Read from each directory's own record, not its name, for
    the reason the synthetic scorer gives.
    """
    found: dict[str, tuple[Path, dict]] = {}
    for record_path in sorted(
        ec.PREDICTION_OUTPUTS.glob("*/predict_provenance.workspace.json")
    ):
        record = json.loads(record_path.read_text(encoding="utf-8"))
        found[record_path.parent.name] = (record_path.parent, record)

    missing = [name for name in explicit if name not in found]
    if missing:
        raise SystemExit(
            f"no prediction directory named {', '.join(missing)} under "
            f"{ec.PREDICTION_OUTPUTS},\n"
            "  or it carries no predict_provenance.workspace.json naming its task and "
            "population."
        )
    chosen = [
        pair
        for name, pair in found.items()
        if name in explicit
        or (not explicit and pair[1].get("population") == POPULATION)
    ]
    for prediction_dir, record in chosen:
        if record.get("population") != POPULATION:
            raise SystemExit(
                f"{prediction_dir.name} holds population {record.get('population')!r}; "
                f"DSL needs {POPULATION!r}.\n"
                "  The correction is defined on the whole curated corpus: the annotated "
                "items are its\n  labelled sample, so a prediction of those alone has "
                "nothing left to correct towards."
            )
        if record.get("task") not in ec.TASKS:
            raise SystemExit(
                f"{prediction_dir.name}: its record names task {record.get('task')!r}."
            )
    if not chosen:
        raise SystemExit(
            f"no {POPULATION} prediction under {ec.PREDICTION_OUTPUTS}.\n"
            f"  Run `make eval-predict TASK=<task> POPULATION={POPULATION}` on the GPU "
            "box, or pull the tree\n  (make transfer-pull PREFIX=predictions)."
        )
    return sorted(
        chosen, key=lambda pair: (ec.TASKS.index(pair[1]["task"]), pair[0].name)
    )


def read_predictions(prediction_dir: Path, task: str) -> pd.DataFrame:
    """One row per predicted item: identity columns plus the label columns that exist.

    Read directly, not through pragmata's score ingestion, because that requires every label
    of the task and the fine-tuned grounding evaluator predicts three of five - which is a
    reason to flag two labels' metrics, not to refuse the other three. The text columns are
    left unread; a corpus file runs to tens of MB of them.

    What the estimator relies on is checked here instead: one row per item, labels that are
    0 or 1, and - for retrieval - every chunk of every query present, since a per-query
    automated value computed from part of a panel is a different quantity.
    """
    path = prediction_dir / "predictions.csv"
    header = list(pd.read_csv(path, nrows=0).columns)
    # Only what is used below: a surrogate need not pass every staged column through.
    identity = [*predict.IDENTITY_COLUMNS[task], "query_id", "source_domain"]
    absent = [column for column in identity if column not in header]
    if absent:
        raise SystemExit(
            f"{path} has no {', '.join(absent)} column.\n"
            "  DSL joins predictions to the export on record_uuid, takes the stratum from "
            "source_domain and\n  the breakdowns through query_id - the columns "
            "`make eval-predict-inputs POPULATION=corpus` stages."
        )
    labels = [label for label in ec.LABELS[task] if label in header]
    frame = pd.read_csv(path, usecols=[*identity, *labels])

    keys = list(ec.ITEM_KEYS[task])
    if frame.duplicated(subset=keys).any():
        raise SystemExit(f"{path} has more than one row per item ({', '.join(keys)}).")
    for label in labels:
        if not frame[label].isin([0, 1]).all():
            raise SystemExit(
                f"{path}: {label} holds values other than 0 and 1 (or is blank on some "
                "rows).\n  A missing automated label cannot be filled in."
            )
    frame = frame.astype({label: "int64" for label in labels})
    if task == "retrieval":
        panels = frame.groupby("record_uuid").agg(
            n=("chunk_id", "size"), k=("n_retrieved_chunks", "max")
        )
        short = panels[panels["n"] != panels["k"]]
        if not short.empty:
            raise SystemExit(
                f"{path}: {len(short)} of {len(panels)} queries do not carry all of their "
                "retrieved chunks."
            )
    return frame


def read_probabilities(
    prediction_dir: Path, task: str, predictions: pd.DataFrame
) -> pd.DataFrame | None:
    """Predicted probabilities per record and label, where the surrogate wrote any.

    A fine-tuned evaluator leaves a `probabilities.csv` beside its predictions - the same
    rows, each label column holding the probability its 0/1 label was cut from. An LLM judge
    leaves none. Where they exist they are further surrogate values for the prediction of
    the human value; the automated-only estimate does not read them. Retrieval has none at
    the grain of a record: its surrogate for a per-query metric is that metric computed from
    the automated labels.
    """
    path = prediction_dir / "probabilities.csv"
    if len(ec.ITEM_KEYS[task]) > 1 or not path.is_file():
        return None
    header = list(pd.read_csv(path, nrows=0).columns)
    labels = [label for label in ec.LABELS[task] if label in header]
    if "record_uuid" not in header:
        raise SystemExit(
            f"{path} has no record_uuid column to join it to predictions.csv on."
        )
    frame = pd.read_csv(path, usecols=["record_uuid", *labels]).set_index("record_uuid")
    missing = set(predictions["record_uuid"]) - set(frame.index)
    if frame.index.duplicated().any() or missing:
        raise SystemExit(
            f"{path} does not hold exactly one row for each record of predictions.csv "
            f"({len(missing)} missing)."
        )
    if not frame.apply(lambda column: column.between(0, 1)).all().all():
        raise SystemExit(
            f"{path}: a label column holds values outside 0 to 1, or blanks."
        )
    return frame


def read_folds(path: Path) -> pd.Series:
    """A committed fold assignment: `fold` by `record_uuid`."""
    frame = pd.read_csv(path)
    absent = [column for column in ("record_uuid", "fold") if column not in frame]
    if absent or frame["record_uuid"].duplicated().any():
        raise SystemExit(
            f"{path} must have a record_uuid and a fold column, one row per record."
        )
    return frame.set_index("record_uuid")["fold"]


def panel_size_cells(units: pd.DataFrame) -> tuple[pd.Series, list[dict]]:
    """Each programme's records split at its median panel size - or left whole.

    The cells of the sensitivity specification, and what they hold, for the provenance. A
    programme is split only if both halves then have MIN_CELL_LABELLED labelled records;
    one that cannot be - all its panels one size, or too few labels on one side - stays a
    single cell with the pi of the main specification.
    """
    cell = pd.Series("all", index=units.index)
    described = []
    for programme, block in units.groupby("stratum", sort=True):
        cut = float(block["panel_size"].median())
        side = np.where(block["panel_size"] > cut, "above", "up_to")
        labelled = block["r"].groupby(side).sum()
        split = len(labelled) == 2 and labelled.min() >= MIN_CELL_LABELLED
        if split:
            cell.loc[block.index] = side
        described.append(
            {
                "programme": programme,
                "split_at_panel_size": cut if split else None,
                "cells": [
                    {
                        "cell": name,
                        "n_population": len(part),
                        "n_labelled": int(part["r"].sum()),
                    }
                    for name, part in block.groupby(cell.loc[block.index], sort=True)
                ],
            }
        )
    return cell, described


def query_meta(corpus_dir: Path) -> tuple[pd.DataFrame, list[Path]]:
    """Per-query metadata from the curated corpus, indexed by `query_id`, and its sources.

    The breakdown columns and the balance covariates. Not carried on the prediction CSVs,
    so read from where staging read the corpus itself. `n_retrieved_chunks` is the length of
    the query's panel.
    """
    paths = [
        path
        for path in sorted(corpus_dir.glob(f"*{ec.CURATED_SUFFIX}"))
        if path.name.removesuffix(ec.CURATED_SUFFIX) not in ec.EXCLUDED_PROGRAMMES
    ]
    rows = [
        {
            "query_id": record.get("query_id"),
            "intent": record.get("intent"),
            "language": record.get("language"),
            "n_retrieved_chunks": len(record.get("chunks") or []),
        }
        for path in paths
        for record in ws.read_jsonl(path)
    ]
    meta = pd.DataFrame(
        rows, columns=["query_id", "intent", "language", "n_retrieved_chunks"]
    )
    meta = meta.dropna(subset=["query_id"]).drop_duplicates("query_id")
    return meta.set_index("query_id"), paths


def read_exclusions(path: Path) -> set[str]:
    """The ids in an exclusion file: one per line, blank lines and `#` comments ignored."""
    ids = {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    if not ids:
        raise SystemExit(f"{path} names no id to exclude.")
    return ids


# --- joining the two sides ---------------------------------------------------------------


def build_units(
    predictions: pd.DataFrame,
    automated: pd.DataFrame,
    labelled: pd.DataFrame,
    meta: pd.DataFrame,
    excluded: set[str],
    probabilities: pd.DataFrame | None,
    folds: pd.Series | None,
    seed: int,
) -> tuple[pd.DataFrame, list[Estimand], dict]:
    """The units table for one task and one surrogate, its estimands, and what was counted.

    One unit per predicted query. Excluded ids - matched against `record_uuid` and
    `query_id` alike - are removed before anything else, so they are in neither the
    population nor the labelled sample and pi is the labelled share of what is left. A unit
    is labelled where the export supplied a human value for its `record_uuid`.

    Every unit gets a fold: the one `folds` names for it, or, with no fold file, one of a
    seeded partition of the units that are left. And where the surrogate wrote
    probabilities, each metric's estimand names those of the labels it reads as further
    predictors of the human value.

    An estimand is built for every metric the surrogate can supply; the rest are the caller's
    to flag. Where the export supplied nothing at all for the task, every unit is unlabelled
    and the estimator says so on each row.
    """
    if labelled.empty:
        labelled = pd.DataFrame(columns=automated.columns)
    units = predictions.drop_duplicates("record_uuid")[
        ["record_uuid", "source_domain", "query_id"]
    ].rename(columns={"record_uuid": "unit_id", "source_domain": "stratum"})
    population = set(units["unit_id"])
    removed = units["unit_id"].isin(excluded) | units["query_id"].isin(excluded)
    units = units[~removed].reset_index(drop=True)

    units["programme"] = units["stratum"]
    known = units["query_id"].isin(meta.index)
    for column in ("intent", "language"):
        units[column] = (
            units["query_id"].map(meta[column]).fillna("unknown").astype(str)
        )
    units["n_retrieved_chunks"] = units["query_id"].map(meta["n_retrieved_chunks"])
    units["r"] = units["unit_id"].isin(labelled.index)
    units["panel_size"] = units["unit_id"].map(
        predictions.groupby("record_uuid").size()
    )
    if folds is None:
        units["fold"] = dsl.assign_folds(units, seed=seed)
    else:
        units["fold"] = units["unit_id"].map(folds)
        if units["fold"].isna().any():
            raise SystemExit(
                f"the fold file names no fold for {int(units['fold'].isna().sum())} of "
                f"{len(units)} predicted records. Every record needs one, labelled or not."
            )

    features = {}
    if probabilities is not None:
        for label in probabilities.columns:
            units[f"p:{label}"] = units["unit_id"].map(probabilities[label])
        features = {
            metric: tuple(f"p:{label}" for label in labels if label in probabilities)
            for metric, labels in human.METRIC_LABELS.items()
        }

    estimands = []
    for column in automated.columns:
        units[f"q:{column}"] = units["unit_id"].map(automated[column])
        units[f"y:{column}"] = units["unit_id"].map(labelled[column])
    for metric in dict.fromkeys(column.split(":")[0] for column in automated.columns):
        if metric == CONDITIONAL_METRIC:
            estimands.append(
                Estimand(
                    metric,
                    f"y:{metric}:num",
                    f"q:{metric}:num",
                    f"y:{metric}:den",
                    f"q:{metric}:den",
                    features=features.get(metric, ()),
                )
            )
        else:
            estimands.append(
                Estimand(
                    metric,
                    f"y:{metric}",
                    f"q:{metric}",
                    features=features.get(metric, ()),
                )
            )

    counts = {
        "n_population": len(units),
        "n_labelled": int(units["r"].sum()),
        "n_excluded": int(removed.sum()),
        # Human values with no predicted counterpart cannot be units: there is no automated
        # value to correct. Zero when the predicted corpus is the one annotated from.
        "n_labelled_outside_population": len(set(labelled.index) - population),
        "n_without_query_meta": int((~known).sum()),
    }
    return units, estimands, counts


def balance_rows(units: pd.DataFrame, estimands: list[Estimand]) -> list[dict]:
    """Labelled against unlabelled units per programme: the automated values, then covariates.

    A categorical covariate is compared level by level, as the share of units at that level.
    Each variable also gets the estimator's pooled row, under the programme `all`.
    """
    table = units[["unit_id", "stratum", "r"]].copy()
    kinds = {}
    for estimand in estimands:
        if estimand.q_den is None:
            parts = {estimand.name: estimand.q}
        else:
            parts = {
                f"{estimand.name}[numerator]": estimand.q,
                f"{estimand.name}[denominator]": estimand.q_den,
            }
        for name, column in parts.items():
            table[name] = units[column]
            kinds[name] = "automated_value"
    table["n_retrieved_chunks"] = units["n_retrieved_chunks"]
    kinds["n_retrieved_chunks"] = "covariate"
    for column in ("intent", "language"):
        for level in sorted(units[column].unique()):
            table[f"{column}={level}"] = (units[column] == level).astype(float)
            kinds[f"{column}={level}"] = "covariate"
    return [
        {**row, "programme": row["stratum"], "variable_kind": kinds[row["variable"]]}
        for row in dsl.balance(table, list(kinds))
    ]


def _text(value, digits: int = 6) -> str:
    """A number for the CSV; blank where it is undefined."""
    return "" if pd.isna(value) else f"{value:.{digits}f}"


def format_estimate(row: dict) -> dict:
    """An estimator row with its numbers rendered, counts and identifiers left alone."""
    return {
        column: _text(value, 4 if column == "ess_gain" else 6)
        if isinstance(value, float)
        else value
        for column, value in row.items()
    }


def format_balance(row: dict) -> dict:
    out = dict(row)
    for column in ("mean_labelled", "mean_unlabelled"):
        out[column] = _text(out[column])
    for column in ("smd", "smd_se", "p_value"):
        out[column] = _text(out[column], 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ec.add_common_args(ap)
    ap.add_argument(
        "--prediction-id",
        action="append",
        default=[],
        metavar="DIR",
        help=(
            "Prediction directory name under data/eval/prediction_outputs/ to correct. "
            "Repeatable; several per task are estimated separately. Default: every corpus "
            "prediction on disk - pass it for anything published."
        ),
    )
    ap.add_argument(
        "--exclude",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "File of record_uuid or query_id values, one per line, to remove from the "
            "population entirely (e.g. the judge's few-shot examples). A fixed, "
            "hand-picked removal: the estimates then describe the corpus without them."
        ),
    )
    ap.add_argument(
        "--corpus-dir",
        type=Path,
        default=None,
        help=(
            "Directory holding the curated *_combined.curated.jsonl files, read for the "
            "per-query metadata (default: as `eval-predict-inputs` resolves it)."
        ),
    )
    ap.add_argument(
        "--min-labelled",
        type=int,
        default=MIN_LABELLED,
        metavar="N",
        help=(
            "Labelled records a programme needs, per task, to be corrected (default "
            f"{MIN_LABELLED}). Programmes below it are left out of every estimate and "
            "reported automated-only. 1 corrects every programme that has a label."
        ),
    )
    ap.add_argument(
        "--ci", type=float, default=0.95, help="Confidence level (default 0.95)."
    )
    ap.add_argument(
        "--folds",
        type=Path,
        default=None,
        metavar="FILE",
        help=(
            "CSV of record_uuid, fold: the partition to cross-fit on, naming a fold for "
            "every predicted record. Pass the evaluators' own where the automated values "
            f"are out-of-fold. Default: a seeded partition into {dsl.N_FOLDS}, drawn within "
            "programme."
        ),
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed of the fold partition when --folds is not given.",
    )
    ap.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Run even if the pragmata pin is dirty or names no commit at all.",
    )
    args = ap.parse_args()

    pin = ws.eval_pragmata()
    ec.require_clean_eval_pin(pin, allow_dirty=args.allow_dirty)
    pg = load_pragmata()

    found = discover_predictions(args.prediction_id)
    meta, meta_paths = query_meta(ec.resolve_corpus_dir(args.corpus_dir))
    excluded = read_exclusions(args.exclude) if args.exclude else set()
    folds = read_folds(args.folds) if args.folds else None

    estimate_rows: list[dict] = []
    balance: list[dict] = []
    surrogates: dict[str, dict] = {}
    matched_exclusions: set[str] = set()

    for prediction_dir, record in found:
        task = record["task"]
        identity = {
            "task": task,
            "evaluator_run_id": record.get("evaluator_run_id", ""),
            "prediction_id": prediction_dir.name,
            "population": POPULATION,
        }
        predictions = read_predictions(prediction_dir, task)
        labelled, human_counts = human_values(args.exports, task, pg, predictions)
        automated = metric_values(predictions, task, pg)
        probabilities = read_probabilities(prediction_dir, task, predictions)
        units, estimands, counts = build_units(
            predictions,
            automated,
            labelled,
            meta,
            excluded,
            probabilities,
            folds,
            args.seed,
        )
        counts |= human_counts
        matched_exclusions |= excluded & (
            set(predictions["record_uuid"]) | set(predictions["query_id"])
        )

        estimated = {estimand.name for estimand in estimands}
        unknown = estimated - set(task_metrics(task))
        if unknown:
            raise SystemExit(
                f"{task}: pragmata reports metric(s) this workspace has no entry for: "
                f"{', '.join(sorted(unknown))}.\n"
                "  Add them to METRIC_LABELS in score_human_annotations.py."
            )
        settings = {"ci_level": args.ci, "min_labelled": args.min_labelled}
        options = {
            "subgroups": SUBGROUPS,
            "min_labelled": args.min_labelled,
            "ci_level": args.ci,
        }
        # Retrieval a second time, with pi by programme x panel-size half: the corrected
        # estimate under the other assumption about which panels got finished.
        under_panel_pi, panel_cells = {}, None
        if task == "retrieval":
            units[PANEL_CELL], panel_cells = panel_size_cells(units)
            under_panel_pi = {
                (row["metric"], row["subgroup"], row["level"]): {
                    "dsl_pi_panel_size": row["dsl"],
                    "dsl_pi_panel_size_se": row["dsl_se"],
                }
                for row in dsl.estimate(units, estimands, pi_cell=PANEL_CELL, **options)
            }
        for row in dsl.estimate(units, estimands, **options):
            row |= under_panel_pi.get(
                (row["metric"], row["subgroup"], row["level"]), {}
            )
            estimate_rows.append(
                {
                    **format_estimate(row),
                    **identity,
                    **settings,
                    "source_labels": ";".join(human.METRIC_LABELS[row["metric"]]),
                }
            )

        strata = [{"programme": s.pop("stratum"), **s} for s in dsl.strata_table(units)]
        below_min = [
            {k: s[k] for k in ("programme", "n_population", "n_labelled")}
            for s in strata
            if s["n_labelled"] < max(args.min_labelled, 1)
        ]
        n_uncorrected = sum(s["n_population"] for s in below_min)
        # What the task's whole-population rows are computed on: the corrected programmes,
        # or everything where there are none.
        basis = [
            s for s in strata if s["n_labelled"] >= max(args.min_labelled, 1)
        ] or strata

        # A metric the surrogate has no label for gets a row saying so and no numbers.
        flagged = [m for m in task_metrics(task) if m not in estimated]
        absent = [
            label for label in ec.LABELS[task] if label not in predictions.columns
        ]
        for metric in flagged:
            estimate_rows.append(
                {
                    **identity,
                    "metric": metric,
                    "subgroup": dsl.OVERALL,
                    "level": dsl.OVERALL,
                    "n_population": sum(s["n_population"] for s in basis),
                    "n_labelled": sum(s["n_labelled"] for s in basis),
                    "n_uncorrected": n_uncorrected,
                    **settings,
                    "source_labels": ";".join(human.METRIC_LABELS[metric]),
                    "status": STATUS_LABELS_INCOMPLETE,
                }
            )

        balance.extend(
            format_balance({**row, **identity})
            for row in balance_rows(units, estimands)
        )
        surrogates[prediction_dir.name] = {
            "task": task,
            "evaluator_run_id": record.get("evaluator_run_id"),
            "evaluator_label_names": record.get("evaluator_label_names"),
            "labels_absent": absent,
            "metrics_not_estimated": flagged,
            **counts,
            "n_uncorrected": n_uncorrected,
            "programmes_below_min_labelled": below_min,
            "strata": strata,
            "predictors": (
                "automated metric value and programme"
                if probabilities is None
                else "automated metric value, predicted probabilities of the labels the "
                "metric reads, and programme"
            ),
            "pi_panel_size_cells": panel_cells,
        }
        print(
            f"  {task} / {prediction_dir.name}: {counts['n_population']} records, "
            f"{counts['n_labelled']} with a human value, {counts['n_excluded']} excluded"
            + (
                f"; {len(below_min)} programme(s) with fewer than {args.min_labelled} "
                f"labelled left uncorrected ({n_uncorrected} records)"
                if below_min
                else ""
            )
            + (f"; not estimated: {', '.join(flagged)}" if flagged else ""),
            file=sys.stderr,
        )
        for count, what in (
            (
                "n_labelled_outside_population",
                "have a human value but no prediction, and are left out",
            ),
            (
                "n_annotated_in_other_programme",
                (
                    "have responses in the export of a programme other than the one "
                    "they are predicted under, which are not used "
                    f"({counts['n_annotated_only_in_other_programme']} have no other "
                    "response and count as unlabelled)"
                ),
            ),
            (
                "n_panels_not_matching_prediction",
                (
                    "have an annotated panel that is not the predicted one, chunk for "
                    "chunk, and count as unlabelled"
                ),
            ),
        ):
            if counts[count]:
                print(
                    f"  note: {counts[count]} {task} record(s) {what}.", file=sys.stderr
                )

    for task in ec.TASKS:
        if task not in {record["task"] for _, record in found}:
            print(f"  {task}: no {POPULATION} prediction", file=sys.stderr)
    unmatched = excluded - matched_exclusions
    if unmatched:
        print(
            f"  note: {len(unmatched)} of {len(excluded)} excluded id(s) match no "
            "predicted query.",
            file=sys.stderr,
        )

    inputs = [
        *ec.export_inputs(args.exports, include_iaa=False),
        *(prediction_dir / "predictions.csv" for prediction_dir, _ in found),
        *(
            prediction_dir / "probabilities.csv"
            for prediction_dir, record in found
            if len(ec.ITEM_KEYS[record["task"]]) == 1
            and (prediction_dir / "probabilities.csv").is_file()
        ),
        *([args.folds] if args.folds else []),
        *meta_paths,
    ]
    prov = ws.provenance(
        script="scripts/eval/dsl_estimates.py",
        inputs=inputs,
        pragmata_src=pg.src_root,
        exports_tree=str(args.exports),
        population=POPULATION,
        excluded_programmes=sorted(ec.EXCLUDED_PROGRAMMES),
        estimator=(
            "design-based supervised learning (Egami, Hinck, Stewart, Wei, NeurIPS 2023): "
            "mean of the pseudo-outcome g + (r / pi)(y - g), g a cross-fitted prediction "
            "of the human value; sandwich variance, normal intervals; unit = record, "
            "stratum = programme (within task); strata with fewer than min_labelled "
            "labelled records are left out of all estimates"
        ),
        learner=(
            f"L2 logistic regression (C = {dsl.LOGISTIC_C}) for a 0/1 human value, ridge "
            f"regression (alpha = {dsl.RIDGE_ALPHA}) clipped to the labelled range "
            "otherwise; scikit-learn. The paper's experiments use generalised random forests"
        ),
        labelling_assumption=(
            "ASSUMED, not designed: labelling random within programme x task, pi = the "
            "labelled share of the programme after exclusions. dsl_pi_panel_size assumes "
            "random within programme x panel-size half instead (retrieval only)"
        ),
        folds=(
            {
                "source": f"seeded partition within programme x labelled, seed {args.seed}",
                "n_folds": dsl.N_FOLDS,
            }
            if args.folds is None
            else {
                "source": str(args.folds),
                "sha256": ws.sha256_file(args.folds),
                "n_folds": int(folds.nunique()),
            }
        ),
        estimand=(
            "the population the corpus was drawn from (superpopulation); intervals are "
            "conservative for the corpus as a fixed list"
        ),
        subgroups=list(SUBGROUPS),
        min_labelled=args.min_labelled,
        filters={
            "response_status": "submitted",
            "calibration": "included, majority-consolidated by pragmata",
            "retrieval_panels": (
                "a record has a human value only if the panel annotated in its own "
                "programme's export is the predicted panel, chunk for chunk; otherwise "
                "it is an unlabelled unit"
            ),
            "programme": (
                "a record's responses are read from the export of the programme its "
                "prediction names (source_domain), and from no other"
            ),
        },
        exclusions=(
            None
            if args.exclude is None
            else {
                "path": str(args.exclude),
                "sha256": ws.sha256_file(args.exclude),
                "n_ids": len(excluded),
                "n_ids_unmatched": len(unmatched),
            }
        ),
        surrogates=surrogates,
        ci_level=args.ci,
    )
    out_dir = ws.stage_report_dir("eval", args.out_dir)
    ws.write_csv(
        out_dir / "dsl_metric_estimates.csv",
        estimate_rows,
        columns=ESTIMATE_COLUMNS,
        prov={**prov, "grain": "prediction x task x metric x subgroup level"},
    )
    ws.write_csv(
        out_dir / "dsl_balance.csv",
        balance,
        columns=BALANCE_COLUMNS,
        prov={
            **prov,
            "grain": "prediction x task x programme x variable, plus one pooled row "
            "(programme = all) per variable",
        },
    )
    print(
        f"wrote {out_dir / 'dsl_metric_estimates.csv'} ({len(estimate_rows)} rows) and "
        f"dsl_balance.csv ({len(balance)} rows) for {len(found)} prediction(s)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
