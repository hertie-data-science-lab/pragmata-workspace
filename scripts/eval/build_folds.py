#!/usr/bin/env python3
"""Build the cross-fitting folds - one assignment per query, shared by all three tasks.

Each evaluator used to be trained on one random split, so only a quarter of the annotated
items ever got a prediction from a model that had not seen them. K-fold cross-fitting gives
every item one: the queries are cut into K folds, and each fold is predicted by a model
trained on the other K-1. The same assignment serves retraining, the LLM judge and the DSL
correction, so it is built once, here, and committed. See
[Synthetic evaluators](../../docs/synthetic-evaluators.md).

The assignment is:

- **grouped by query** - every row of a query, in every task, lands in the same fold. A
  retrieval panel, its grounding record and its generation record share one question, and a
  model that trained on one must not be scored on another;
- **stratified by programme** - each programme's queries are dealt across the folds evenly;
- **label-blind random, redrawn only where the training library would refuse a fold** -
  within a programme the queries are put in a seeded random order and dealt round-robin.
  Nothing about an item's labels decides its fold in that deal: a partition that depends
  on the outcome would make the folds a function of what they are used to estimate;
- **repeated** - R such partitions, repetition r at seed + r. Repetition 0 is the primary
  one, which the headline numbers use; the others show how much a number moves with the
  partition. A repetition's seed is also the seed its fold runs are trained at, so the
  spread across repetitions carries both.

**The one way the partition depends on the labels.** tlmtc reads a held-out fold as its
test file and refuses a run whose test file lacks a class of a label it trains; it also
cuts a validation split out of the training remainder, which needs MIN_TRAIN_CLASS items of
each class. A deal that leaves a TRAINED label (eval_common.TRAINED_LABELS) short on either
side cannot be trained at all. Such a draw is rejected whole and the repetition is dealt
again, as blindly as before, at the next seed of a fixed sequence - seed + r, then
+ REDRAW_STRIDE each time - until a draw passes, at most MAX_DRAWS draws. So a repetition is
the first deal in its sequence that the training library accepts: the labels can reject a
draw, and they never place a query. Classes are counted as training will see them, by
pragmata's own consolidation over the trained labels, tie rule included.

Every rejected draw is recorded with its seed and the label, fold and counts that rejected
it, in the provenance sidecar and the feasibility report. A build with no rejected draw is
label-blind outright; one with rejected draws is label-blind given that every fold can be
trained, and the record says which labels made the difference. A label that is not trained
never rejects a draw. The seed a repetition's fold runs are trained at stays seed + r
however many draws were rejected.

It is a pure function of the export, K, R and the seed. If no draw of a repetition passes -
a trained label with fewer items of a class than there are folds never can - the build says
what the first, plain deal lacks and writes nothing.

Writes three files, all safe to publish - no annotator ids and no query text:

  folds.csv                  record_uuid, query_key, programme, fold_rep0 .. fold_rep<R-1>
  folds.csv.provenance.json  freeze date, seed, K, R, the draws, query key version, counts,
                             output sha256
  folds.feasibility.md       the draws, and per repetition x task x label x fold class counts

Usage:
  scripts/eval/build_folds.py                       # the pinned freeze -> configs/eval/folds/
  scripts/eval/build_folds.py --exports TREE --out-dir DIR   # a non-canonical tree, elsewhere
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))

import eval_common as ec
import predict_evaluators as pe
import workspace as ws

DEFAULT_K = 5
DEFAULT_REPETITIONS = 3
# The seed every published split used (configs/eval/training/_common.yaml). Repetition r is
# dealt at DEFAULT_SEED + r - unless that draw is rejected, see MAX_DRAWS - and its fold runs
# are trained at DEFAULT_SEED + r either way.
DEFAULT_SEED = 42
# A repetition whose deal cannot be trained is dealt again: draw d of repetition r is dealt
# at seed + r + REDRAW_STRIDE * d, and the first of MAX_DRAWS draws that can be trained is
# the repetition. The stride keeps one repetition's redraws clear of every other
# repetition's seeds, so main() holds the number of repetitions under it.
MAX_DRAWS = 50
REDRAW_STRIDE = 1000
# The fewest items of a class a training remainder may hold, for a label that is trained.
# tlmtc cuts a stratified validation split out of the remainder, and that split failed with
# two.
MIN_TRAIN_CLASS = 3
# A label is reported only with this many items in its smaller class. Below it a held-out
# fold is expected to lack a class now and then, and the report marks where.
REPORTING_FLOOR = 20


def item_labels(pooled: pd.DataFrame, task: str) -> pd.DataFrame:
    """One row per item: its item key columns and every label, majority-consolidated.

    At the grain tlmtc trains on, because that is the grain feasibility is checked at - a
    label with five positive response rows on two items has two positives, not five.
    Trained labels (ec.TRAINED_LABELS) are consolidated over the trained label set, by
    pragmata's own consolidation and its tie rule, exactly as a training run consolidates
    them - so the counts here are the ones tlmtc will see. A tied label takes the value of
    one of the item's responses, chosen by their order in the export, so a count - and with
    it which draws are rejected - belongs to the export as it stands, row order included. A
    task's untrained labels are consolidated over all of its labels, which is what they
    would be if they were trained. ec.consolidated_items says why the two
    differ.
    """
    keys = list(ec.ITEM_KEYS[task])
    trained = ec.TRAINED_LABELS[task]
    items = ec.consolidated_items(pooled, task)[[*keys, *ec.LABELS[task]]]
    if trained != ec.LABELS[task]:
        narrowed = ec.consolidated_items(pooled, task, trained)[[*keys, *trained]]
        items = items.drop(columns=list(trained)).merge(
            narrowed, on=keys, validate="one_to_one"
        )
    return items.astype({label: "int64" for label in ec.LABELS[task]})


def corpus_queries(corpus_dir: Path) -> dict[str, str]:
    """record_uuid -> query text for every curated record, through pragmata's own identity.

    Needed because the grounding export has no query column: a grounding record whose query
    was annotated in neither other task can only be traced to its question through the
    curated corpus. The identity is pragmata's `derive_record_uuid` over the same projected
    record `predict_evaluators.stage_corpus` builds, so a corpus record and its export rows
    meet on the same `record_uuid` by construction. A record the import contract rejects is
    skipped: it never reached Argilla, so no export row can be waiting for it.
    """
    ec.pragmata_eval()
    from pragmata.core.annotation.record_builder import derive_record_uuid
    from pragmata.core.schemas.annotation_import import QueryResponsePair

    queries: dict[str, str] = {}
    for path in sorted(corpus_dir.glob(f"*{ec.CURATED_SUFFIX}")):
        for record in ws.read_jsonl(path):
            payload = {
                **{f: record.get(f) for f in pe.PAIR_FIELDS},
                "chunks": [
                    {f: chunk.get(f) for f in pe.CHUNK_FIELDS}
                    for chunk in (record.get("chunks") or [])
                ],
            }
            try:
                pair = QueryResponsePair.model_validate(payload)
            except Exception:  # pydantic's ValidationError; see stage_corpus
                pair = None
            if pair is not None:
                queries[derive_record_uuid(pair)] = pair.query
    return queries


def record_queries(
    pooled: dict[str, pd.DataFrame], corpus: dict[str, str] | None = None
) -> pd.DataFrame:
    """Every annotated record with the key and programme of its query.

    Returns ``record_uuid, query_key, programme, key_source``, one row per record, sorted.

    The query text comes from the export where it has it - the retrieval and generation rows
    of the same record - and otherwise from ``corpus``. A record traceable through neither
    gets a key derived from its own `record_uuid`, which makes it a query of one
    (`key_source` "record"); main() decides whether that is acceptable.

    A query's programme is the first, alphabetically, of the programmes its records were
    exported under. The same pair can sit in two programmes' curated files, and a query has
    to be dealt into exactly one stratum.
    """
    text = pd.concat(
        [pooled[task][["record_uuid", "query"]] for task in ("retrieval", "generation")]
    ).drop_duplicates()
    text["query_key"] = text["query"].map(ec.query_key)
    text = text.drop(columns="query").drop_duplicates()
    if text["record_uuid"].duplicated().any():
        raise SystemExit(
            "a record_uuid is exported under two different queries, so it cannot be\n"
            "  assigned to one. record_uuid is a content hash that includes the query; the\n"
            "  export tree is not what this script assumes."
        )
    from_export = text.set_index("record_uuid")["query_key"]

    records = (
        pd.concat(
            [frame[["record_uuid", "source_domain"]] for frame in pooled.values()]
        )
        .groupby("record_uuid")["source_domain"]
        .min()
        .rename("record_programme")
        .reset_index()
    )
    records["query_key"] = records["record_uuid"].map(from_export)
    records["key_source"] = np.where(records["query_key"].notna(), "export", "record")
    missing = records["query_key"].isna()
    if corpus:
        found = missing & records["record_uuid"].isin(corpus.keys())
        records.loc[found, "query_key"] = records.loc[found, "record_uuid"].map(
            lambda record_uuid: ec.query_key(corpus[record_uuid])
        )
        records.loc[found, "key_source"] = "corpus"
        missing = records["query_key"].isna()
    # A separate namespace from the text hash, so a record key can never collide with the
    # key of a query whose text happens to be a record_uuid.
    records.loc[missing, "query_key"] = records.loc[missing, "record_uuid"].map(
        lambda record_uuid: hashlib.sha256(
            f"record_uuid:{record_uuid}".encode()
        ).hexdigest()
    )
    records["programme"] = records.groupby("query_key")["record_programme"].transform(
        "min"
    )
    return (
        records[["record_uuid", "query_key", "programme", "key_source"]]
        .sort_values(["query_key", "record_uuid"])
        .reset_index(drop=True)
    )


def query_text_agreement(
    pooled: dict[str, pd.DataFrame], corpus: dict[str, str]
) -> dict[str, int]:
    """Counts: does a record's query read the same in the export and in the corpus?

    The folds mix the two sources. An annotated record is keyed by its EXPORT text where
    the export has one, and by its corpus text where it does not; an unannotated corpus
    record is then given the fold of whichever annotated query its CORPUS text keys to
    (ec.corpus_fold_resolver). That is one question, one fold, only if the two texts of a
    record give the same key - which `record_uuid` being a content hash over the query
    suggests and nothing enforces: an export is a round trip through Argilla and a CSV.

    For the records that have both: how many differ as raw text, and how many differ
    under the key. The first is expected to be small and harmless; the second is a
    question that can sit in two folds, and should be zero.
    """
    text = pd.concat(
        [pooled[task][["record_uuid", "query"]] for task in ("retrieval", "generation")]
    ).drop_duplicates()
    both = text[text["record_uuid"].isin(corpus.keys())]
    corpus_text = both["record_uuid"].map(corpus)
    raw = both["query"] != corpus_text
    keyed = both["query"].map(ec.query_key) != corpus_text.map(ec.query_key)
    return {
        "n_records_in_export_and_corpus": int(both["record_uuid"].nunique()),
        "n_records_raw_text_differs": int(both.loc[raw, "record_uuid"].nunique()),
        "n_records_query_key_differs": int(both.loc[keyed, "record_uuid"].nunique()),
    }


def assign_folds(programme: pd.Series, k: int, seed: int) -> pd.Series:
    """Deal queries into ``k`` folds at random, evenly within each programme.

    ``programme`` maps each query key to its programme. Returns the fold of each query, in
    the same order. One call is one repetition.

    Within a programme the queries are put in a seeded random order and dealt round-robin,
    and the deal carries on from one programme to the next where the last one stopped. So a
    programme's per-fold query counts never differ by more than one, and nor do the folds'
    totals.

    The random order is the order of sha256 over the seed, the programme and the query key.
    That is a seeded permutation which needs no random number generator: it does not depend
    on the order of the input rows, on a library's generator or its version, or on which
    other queries are present. Above all it does not depend on any label. The folds are a
    partition of the questions, made without looking at the answers.
    """
    folds: dict[str, int] = {}
    for name in sorted(set(programme)):
        keys = sorted(
            programme.index[programme == name],
            key=lambda key: hashlib.sha256(
                f"{seed}\t{name}\t{key}".encode()
            ).hexdigest(),
        )
        for key in keys:
            folds[key] = len(folds) % k
    return pd.Series(folds, name="fold").reindex(programme.index)


def label_summary(items: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per task x label: its items by class, whether it is trained and reported.

    ``reported`` is the reporting floor: a label is reported only with REPORTING_FLOOR items
    in its smaller class. It decides nothing here - it says how to read a held-out fold
    that lacks a class.
    """
    rows = []
    for task, frame in items.items():
        for label in ec.LABELS[task]:
            n_positive = int((frame[label] == 1).sum())
            n_negative = int((frame[label] == 0).sum())
            rows.append(
                {
                    "task": task,
                    "label": label,
                    "trained": label in ec.TRAINED_LABELS[task],
                    "n_positive": n_positive,
                    "n_negative": n_negative,
                    "reported": min(n_positive, n_negative) >= REPORTING_FLOOR,
                }
            )
    return pd.DataFrame(rows)


def fold_class_counts(
    items: dict[str, pd.DataFrame], record_fold: pd.Series, k: int
) -> pd.DataFrame:
    """Items by class on both sides of every fold: task x label x held-out fold.

    ``record_fold`` maps record_uuid to its fold in one repetition. ``n_positive`` and
    ``n_negative`` are the held-out fold's; the ``_train`` pair is the training remainder,
    everything outside it.
    """
    rows = []
    for task, frame in items.items():
        fold = frame["record_uuid"].map(record_fold)
        for label in ec.LABELS[task]:
            positive = frame[label] == 1
            for held_out in range(k):
                inside = fold == held_out
                rows.append(
                    {
                        "task": task,
                        "label": label,
                        "trained": label in ec.TRAINED_LABELS[task],
                        "fold": held_out,
                        "n_positive": int((positive & inside).sum()),
                        "n_negative": int((~positive & inside).sum()),
                        "n_positive_train": int((positive & ~inside).sum()),
                        "n_negative_train": int((~positive & ~inside).sum()),
                    }
                )
    return pd.DataFrame(rows)


def infeasible(counts: pd.DataFrame) -> list[dict]:
    """The folds that cannot be trained: rep, task, label, fold, side and the counts.

    Only labels that are trained can fail, on either side of a fold:

    - **training** - the remainder holds fewer than MIN_TRAIN_CLASS items of a class. tlmtc
      cuts a stratified validation split out of the remainder and needs the class on both
      sides of that split too.
    - **heldout** - the held-out fold lacks a class altogether. tlmtc reads the held-out
      fold as its test file and applies its data contract to it, which requires positive
      and negative examples in every label column, so the run is refused before it starts.

    A label that is not trained cannot fail: a held-out fold without one of its classes
    only leaves that fold's metric undefined (one_class_folds). So this is also the whole of
    what can reject a draw.
    """
    failing = []
    for row in counts[counts["trained"]].itertuples():
        for side, pair in (
            ("training", (row.n_positive_train, row.n_negative_train)),
            ("heldout", (row.n_positive, row.n_negative)),
        ):
            if min(pair) < (MIN_TRAIN_CLASS if side == "training" else 1):
                failing.append(
                    {
                        "rep": int(row.rep),
                        "task": row.task,
                        "label": row.label,
                        "fold": int(row.fold),
                        "side": side,
                        "n_positive": int(pair[0]),
                        "n_negative": int(pair[1]),
                    }
                )
    return failing


def one_class_folds(counts: pd.DataFrame) -> list[dict]:
    """Every held-out fold that lacks a class, trained or not: rep, task, label, fold.

    Where a per-fold metric is undefined. Expected for a label under the reporting floor.
    """
    short = counts[(counts["n_positive"] == 0) | (counts["n_negative"] == 0)]
    return [
        {
            "rep": int(row.rep),
            "task": row.task,
            "label": row.label,
            "fold": int(row.fold),
        }
        for row in short.itertuples()
    ]


def _failure_lines(failing: list[dict]) -> list[str]:
    if not failing:
        return [
            (
                "None: for every trained label, every training remainder holds at least "
                f"{MIN_TRAIN_CLASS} items of each class and every held-out fold holds both."
            )
        ]
    lines = []
    for row in failing:
        what = (
            f"the training remainder holds {row['n_positive']} positive / "
            f"{row['n_negative']} negative item(s), fewer than {MIN_TRAIN_CLASS} of one"
            if row["side"] == "training"
            else f"the held-out fold holds {row['n_positive']} positive / "
            f"{row['n_negative']} negative item(s), and tlmtc refuses a test file "
            "without both"
        )
        lines.append(
            f"- repetition {row['rep']}, fold {row['fold']}, "
            f"`{row['task']}/{row['label']}`: {what}."
        )
    return lines


def redraw_labels(draws: list[dict]) -> list[str]:
    """The labels that rejected a draw, as ``task/label``, sorted."""
    return sorted(
        {
            f"{row['task']}/{row['label']}"
            for draw in draws
            for rejected in draw["rejected"]
            for row in rejected["failing"]
        }
    )


def _draw_lines(draws: list[dict]) -> list[str]:
    """What was dealt and what was rejected, one line per repetition and rejected draw."""
    lines = []
    for draw in draws:
        if draw["deal_seed"] is None:
            lines.append(
                f"- repetition {draw['rep']}: NOT DEALT - all {draw['n_rejected']} "
                f"draws from seed {draw['training_seed']} were rejected."
            )
        elif not draw["rejected"]:
            lines.append(
                f"- repetition {draw['rep']}: dealt at seed {draw['deal_seed']}, the "
                "first draw. No draw rejected."
            )
        else:
            lines.append(
                f"- repetition {draw['rep']}: dealt at seed {draw['deal_seed']}, after "
                f"{draw['n_rejected']} rejected draw(s). Its fold runs train at seed "
                f"{draw['training_seed']} all the same."
            )
        for rejected in draw["rejected"]:
            why = "; ".join(
                f"fold {row['fold']} `{row['task']}/{row['label']}` "
                f"{'training remainder' if row['side'] == 'training' else 'held-out'} "
                f"{row['n_positive']} / {row['n_negative']}"
                for row in rejected["failing"]
            )
            lines.append(f"  - seed {rejected['deal_seed']} rejected: {why}")
    return lines


def feasibility_report(
    *,
    title: str,
    records: pd.DataFrame,
    assignment: pd.DataFrame,
    labels: pd.DataFrame,
    counts: pd.DataFrame,
    failing: list[dict],
    k: int,
    draws: list[dict],
) -> str:
    """The feasibility report as markdown: counts only, so it is as publishable as the ids."""
    queries = assignment.drop_duplicates("query_key")
    lines = [
        f"# Fold feasibility - {title}",
        "",
        (
            f"K={k}, {len(draws)} repetition(s), trained at seeds "
            f"{', '.join(str(draw['training_seed']) for draw in draws)}. "
            f"{len(queries)} queries, {len(records)} annotated records."
        ),
        (
            "The folds are label-blind random, redrawn only where the training library "
            "would refuse a fold: grouped by query, stratified by programme, and dealt "
            "without reference to any label. Repetition 0 is the primary partition."
        ),
        (
            "Counts are items - each record's responses consolidated by pragmata's own "
            "majority rule over the trained labels, which is what tlmtc is given."
        ),
        "",
        "## Draws",
        "",
        (
            "A draw is rejected when a trained label leaves a held-out fold without a "
            f"class or a training remainder with fewer than {MIN_TRAIN_CLASS} items of "
            "one, because tlmtc refuses to train on it; the repetition is then dealt again "
            f"at the next seed (+{REDRAW_STRIDE}), up to {MAX_DRAWS} draws. Counts below "
            "are positive / negative items."
        ),
        (
            f"**{sum(draw['n_rejected'] for draw in draws)} draw(s) rejected.** "
            + (
                "This is the one way the partition depends on the labels, and the labels "
                f"that made it so are: {', '.join(f'`{name}`' for name in redraw_labels(draws))}."
                if redraw_labels(draws)
                else "The partition is label-blind: no label had any part in it."
            )
        ),
        "",
        *_draw_lines(draws),
        "",
        "## Labels",
        "",
        (
            f"`reported` is the reporting floor: {REPORTING_FLOOR} items in the smaller "
            "class. A held-out fold may lack a class of a label under it."
        ),
        "",
        "| task | label | trained | positive | negative | reported |",
        "|---|---|---|---|---|---|",
    ]
    for row in labels.itertuples():
        lines.append(
            f"| {row.task} | {row.label} | {'yes' if row.trained else 'no'} | "
            f"{row.n_positive} | {row.n_negative} | {'yes' if row.reported else 'no'} |"
        )

    lines += ["", "## What cannot be trained", ""]
    if failing:
        lines += [
            (
                "No draw of the repetition(s) below could be trained. These are the cases "
                "of the first, plain deal, which is also what the tables further down show:"
            ),
            "",
        ]
    lines += _failure_lines(failing)

    header = " | ".join(f"fold {j}" for j in range(k))
    for draw in draws:
        rep = draw["rep"]
        dealt = (
            f"dealt at seed {draw['deal_seed']}"
            if draw["deal_seed"] is not None
            else f"not dealt - the rejected first draw, seed {draw['training_seed']}"
        )
        per_programme = pd.crosstab(queries["programme"], queries[ec.fold_column(rep)])
        lines += [
            "",
            f"## Repetition {rep} (training seed {draw['training_seed']}, {dealt})",
            "",
            "Queries per programme and fold:",
            "",
            f"| programme | {header} |",
            "|---|" + "---|" * k,
        ]
        for programme, row in per_programme.iterrows():
            cells = " | ".join(str(int(row.get(j, 0))) for j in range(k))
            lines.append(f"| {programme} | {cells} |")
        lines += [
            "",
            (
                "Positive / negative items in each held-out fold; a cell in bold lacks a "
                "class, so the label's metric is undefined in that fold. `least in "
                "training` is the smallest class count any training remainder is left "
                "with."
            ),
            "",
            f"| task | label | {header} | least in training |",
            "|---|---|" + "---|" * (k + 1),
        ]
        in_rep = counts[counts["rep"] == rep]
        for (task, label), group in in_rep.groupby(["task", "label"], sort=False):
            cells = []
            for row in group.itertuples():
                cell = f"{row.n_positive} / {row.n_negative}"
                short = not (row.n_positive and row.n_negative)
                cells.append(f"**{cell}**" if short else cell)
            least = int(group[["n_positive_train", "n_negative_train"]].min().min())
            lines.append(f"| {task} | {label} | {' | '.join(cells)} | {least} |")
    return "\n".join(lines) + "\n"


def build(
    pooled: dict[str, pd.DataFrame],
    records: pd.DataFrame,
    *,
    k: int,
    seed: int,
    repetitions: int = DEFAULT_REPETITIONS,
) -> dict:
    """Everything main() writes, from the pooled export and its record_queries table.

    Repetition r is dealt at ``seed + r`` and, while that draw cannot be trained, again at
    ``+ REDRAW_STRIDE`` up to MAX_DRAWS draws. So a repetition does not depend on how many
    others are built beside it: repetition 0 is the same partition whatever ``repetitions``
    is, and repetition r of one seed is repetition 0 of seed + r.

    ``draws`` has one entry per repetition: ``training_seed`` (seed + r, whatever was
    drawn), ``deal_seed`` (the seed of the draw that was kept, None if none passed),
    ``n_rejected`` and ``rejected`` - each rejected draw's seed and the `infeasible` rows
    that rejected it. Where no draw passed, the repetition's column and counts are those of
    its first, plain deal, and ``infeasible`` lists what that deal lacks.
    """
    items = {task: item_labels(pooled[task], task) for task in ec.TASKS}
    programme = records.drop_duplicates("query_key").set_index("query_key")["programme"]
    assignment = records[list(ec.FOLD_ID_COLUMNS)].copy()
    record_key = records.set_index("record_uuid")["query_key"]
    seeds = [seed + rep for rep in range(repetitions)]
    counts, draws, failing = [], [], []
    for rep, rep_seed in enumerate(seeds):
        rejected = []
        for draw in range(MAX_DRAWS):
            deal_seed = rep_seed + REDRAW_STRIDE * draw
            folds = assign_folds(programme, k, deal_seed)
            dealt = fold_class_counts(items, record_key.map(folds), k).assign(rep=rep)
            short = infeasible(dealt)
            if not short:
                break
            rejected.append({"deal_seed": deal_seed, "failing": short})
            if draw == 0:
                first = (folds, dealt)
        else:
            deal_seed = None
            folds, dealt = first
            failing += rejected[0]["failing"]
        assignment[ec.fold_column(rep)] = assignment["query_key"].map(folds).astype(int)
        counts.append(dealt)
        draws.append(
            {
                "rep": rep,
                "training_seed": rep_seed,
                "deal_seed": deal_seed,
                "n_rejected": len(rejected),
                "rejected": rejected,
            }
        )
    counts = pd.concat(counts, ignore_index=True)
    return {
        "assignment": assignment,
        "items": items,
        "seeds": seeds,
        "draws": draws,
        "labels": label_summary(items),
        "counts": counts,
        "infeasible": failing,
        "one_class_folds": one_class_folds(counts),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--exports",
        type=Path,
        default=ec.FROZEN_EXPORTS,
        help="Annotation export tree to read (default: the frozen canonical export).",
    )
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=None,
        help=(
            "Directory holding the curated *_combined.curated.jsonl files, read only to "
            "trace a grounding record to its query (default: data/publikationsbot/, "
            "falling back to data/transfer/publikationsbot/)."
        ),
    )
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="Number of folds.")
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=(
            "Seed of repetition 0; repetition r is trained at seed + r and dealt at it, "
            f"or at the first of the next seeds (+{REDRAW_STRIDE}) whose deal can be trained."
        ),
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=DEFAULT_REPETITIONS,
        help="Number of partitions to deal. Repetition 0 is the primary one.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "Output directory (default: configs/eval/folds/, which only an assignment "
            "built on the pinned freeze may be written to)."
        ),
    )
    args = parser.parse_args()
    if args.k < 2:
        raise SystemExit("--k must be at least 2.")
    if not 1 <= args.repetitions < REDRAW_STRIDE:
        raise SystemExit(f"--repetitions must be from 1 to {REDRAW_STRIDE - 1}.")

    exports = ec.resolve_exports(args.exports)
    canonical = ec.is_canonical_exports(exports)
    out_dir = args.out_dir or ec.FOLDS_DIR
    # configs/eval/folds/ is a pin, like configs/eval/freeze.conf: the assignment there is
    # the one every cross-fitted number rests on. An assignment built from some other tree
    # must not be able to land in it by default and be committed as if it were.
    if not canonical and out_dir.resolve() == ec.FOLDS_DIR.resolve():
        raise SystemExit(
            f"{exports} is not the pinned freeze, so its folds do not belong in\n"
            f"  {ec.FOLDS_DIR.relative_to(ws.ROOT)}/ - that directory holds the one "
            "committed assignment.\n"
            "  Pass --out-dir to write a non-canonical assignment somewhere else."
        )

    pooled = ec.pool_submitted(exports)

    # The corpus traces the grounding records the export cannot, and is what the export's
    # own query text is checked against. It is never guessed at for a non-canonical tree:
    # the default corpus belongs to the pinned freeze.
    corpus_dir = None
    corpus: dict[str, str] = {}
    if canonical or args.corpus_dir is not None:
        corpus_dir = ec.resolve_corpus_dir(args.corpus_dir)
        corpus = corpus_queries(corpus_dir)
    records = record_queries(pooled, corpus)
    agreement = query_text_agreement(pooled, corpus)
    if agreement["n_records_query_key_differs"]:
        print(
            f"WARNING: {agreement['n_records_query_key_differs']} record(s) have a query "
            "that keys differently in the export and in the corpus.\n  Such a question "
            "can be dealt into one fold as annotated and hashed into another as corpus. "
            "Run\n  `make eval-audit-queries` and resolve it before training on these "
            "folds.",
            file=sys.stderr,
        )

    built = build(
        pooled, records, k=args.k, seed=args.seed, repetitions=args.repetitions
    )
    key_sources = records["key_source"].value_counts().to_dict()
    unresolved = int(key_sources.get("record", 0))
    if unresolved and canonical:
        raise SystemExit(
            f"{unresolved} annotated record(s) cannot be traced to a query: their\n"
            "  record_uuid is in neither the retrieval or generation export nor the curated\n"
            f"  corpus at {corpus_dir}. The pinned assignment groups by query without\n"
            "  exception, so this is an error rather than a fallback."
        )
    if unresolved:
        print(
            f"note: {unresolved} record(s) could not be traced to a query (the grounding "
            "export has no\n  query column, and no curated corpus was given) - each is "
            "treated as a query of its own.\n  Acceptable for a non-canonical build only; "
            "recorded in the provenance sidecar.",
            file=sys.stderr,
        )

    title = (
        f"freeze {ec.FREEZE_DATE}"
        if canonical
        else "NON-CANONICAL export tree, not citable"
    )
    report = feasibility_report(
        title=title,
        records=records,
        assignment=built["assignment"],
        labels=built["labels"],
        counts=built["counts"],
        failing=built["infeasible"],
        k=args.k,
        draws=built["draws"],
    )
    # MAX_DRAWS deals of a repetition and not one the training library would accept: a
    # label that cannot be trained in every fold at all. What to do about it is a decision,
    # so nothing is written.
    if built["infeasible"]:
        undealt = [draw["rep"] for draw in built["draws"] if draw["deal_seed"] is None]
        print(report)
        raise SystemExit(
            f"repetition(s) {', '.join(map(str, undealt))} cannot be trained in any of "
            f"{MAX_DRAWS} draws, so no assignment was written.\n"
            f"  {len(built['infeasible'])} case(s) in the first, plain deal:\n"
            + "\n".join(_failure_lines(built["infeasible"]))
            + "\n  A trained label with fewer items of a class than there are folds can "
            "never pass. Decide what\n  to do about each label above - for one under the "
            "reporting floor, not training it\n  (eval_common.TRAINED_LABELS) - and rebuild."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / ec.FOLDS_CSV.name
    built["assignment"].to_csv(
        target, index=False, encoding="utf-8", lineterminator="\n"
    )
    report_path = out_dir / "folds.feasibility.md"
    report_path.write_text(report, encoding="utf-8")

    programmes = ec.programmes(exports)
    inputs = [exports / p / f"{task}.csv" for p in programmes for task in ec.TASKS]
    if corpus_dir is not None:
        inputs += sorted(corpus_dir.glob(f"*{ec.CURATED_SUFFIX}"))
    prov = ws.provenance(
        script="scripts/eval/build_folds.py",
        inputs=inputs,
        # ec.export_stamp: the pinned date for the pinned freeze only, and the hash of
        # the export files themselves - which is what staging compares, not the date.
        **ec.export_stamp(exports),
        k=args.k,
        seed=args.seed,
        repetitions=args.repetitions,
        # Repetition r's seed: what its fold runs train at, and where its deal started.
        rep_seeds=built["seeds"],
        # What it was dealt at: rep_seeds[r] unless draws were rejected, each of which is
        # listed in `draws` with its seed and the label, fold and counts that rejected it.
        deal_seeds=[draw["deal_seed"] for draw in built["draws"]],
        max_draws=MAX_DRAWS,
        redraw_stride=REDRAW_STRIDE,
        n_rejected_draws=sum(draw["n_rejected"] for draw in built["draws"]),
        # The one way the partition depends on the labels. Empty: it does not.
        redraw_labels=redraw_labels(built["draws"]),
        draws=built["draws"],
        primary_repetition=0,
        grouping=(
            "query, keyed by sha256 of its letters and digits (eval_common.query_key)"
        ),
        query_key_version=ec.QUERY_KEY_VERSION,
        stratification=(
            "programme (per-fold query counts within one); otherwise label-blind random, "
            "by sha256 of seed, programme and query key, redrawn only where the training "
            "library would refuse a fold (draws)"
        ),
        row_filter="submitted",
        programmes=programmes,
        excluded_programmes=sorted(ec.EXCLUDED_PROGRAMMES),
        n_queries=int(records["query_key"].nunique()),
        n_records=len(records),
        n_items={task: len(frame) for task, frame in built["items"].items()},
        n_queries_per_fold={
            str(rep): [
                int(n)
                for n in built["assignment"]
                .drop_duplicates("query_key")[ec.fold_column(rep)]
                .value_counts()
                .reindex(range(args.k), fill_value=0)
            ]
            for rep in range(args.repetitions)
        },
        query_key_sources=key_sources,
        # Export text against corpus text, for the records that have both.
        query_text_agreement=agreement,
        min_train_class=MIN_TRAIN_CLASS,
        reporting_floor=REPORTING_FLOOR,
        labels=built["labels"].to_dict(orient="records"),
        # Held-out folds lacking a class - none of a trained label, or the draw would have
        # been rejected. Where a per-fold metric is undefined.
        heldout_one_class_folds=built["one_class_folds"],
        feasibility_report_sha256=ws.sha256_file(report_path),
        output_sha256=ws.sha256_file(target),
    )
    ec.sidecar_path(target).write_text(
        json.dumps(prov, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(report)
    for line in _draw_lines(built["draws"]):
        print(line, file=sys.stderr)
    print(f"wrote {target}", file=sys.stderr)
    print(f"wrote {report_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
