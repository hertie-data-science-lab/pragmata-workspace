#!/usr/bin/env python3
"""Connect annotated records back to the query that produced them, and cut by facet.

The annotation exports carry the query TEXT but no `query_id`, so nothing downstream can
say which querygen scenario an annotation belongs to. This resolves that join and emits
three files:

  annotation_query_join.csv        (programme, task, record_uuid) -> query_id + facets
  reliability_by_query_facet.csv   agreement per facet value, over calibration items
  label_rates_by_query_facet.csv   label prevalence per facet value, over every response

Read the reliability file with its `n_items` column in view. Calibration is ~30 items per
programme x task; sliced across 16 intents a cell holds one or two items, where Krippendorff
alpha is noise. Alpha is therefore written only above `--alpha-floor` items and left blank
below it, while percentage agreement — which degrades honestly at small n — is always
written. The label-rate file runs on every submitted response rather than the calibration
subset, so it is the one with the power to answer "is this facet harder", and it is the one
to lead with.

Usage:
  scripts/eval/annotation_query_join.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))

import eval_common as ec
import workspace as ws

JOIN_COLUMNS = [
    "programme",
    "task",
    "record_uuid",
    "query_id",
    "language",
    *ec.QUERY_META,
    # Response counts at query grain, so a consumer can pick a denominator without
    # re-reading the export: how many submitted responses this record drew, from how many
    # distinct annotators, and whether it was part of the overlapped calibration set.
    "n_responses",
    "n_annotators",
    "calibration",
]

RELIABILITY_COLUMNS = [
    "facet",
    "facet_value",
    "task",
    "label",
    "n_items",
    "n_annotators",
    "pct_agreement",
    "alpha",
]

RATE_COLUMNS = [
    "facet",
    "facet_value",
    "task",
    "label",
    "n_responses",
    "n_true",
    "rate_true",
]


def _iaa_primitives():
    """pragmata's own alpha and percentage-agreement functions.

    Imported rather than reimplemented so a facet-level number is computed the same way
    as the published per-programme ones in `iaa/report.json`. A local reimplementation
    would be a second definition of agreement that could drift from the report's.
    """
    from pragmata.core.annotation.iaa import (
        krippendorff_alpha_nominal,
        percentage_agreement,
    )

    return krippendorff_alpha_nominal, percentage_agreement


def _matrix(rows: pd.DataFrame, label: str) -> np.ndarray:
    """(annotators x items) matrix of one label, NaN where an annotator did not respond.

    The shape pragmata's IAA primitives take. Built from `item_key`, which `iaa_universe`
    has already set to the same composite key the published report groups on.
    """
    pivot = rows.pivot_table(
        index="annotator_id",
        columns="item_key",
        values=label,
        aggfunc="first",
    )
    return pivot.astype(float).to_numpy()


def join_rows(
    exports: Path, corpus_dir: Path
) -> tuple[list[dict], dict[str, pd.DataFrame], int]:
    """(join rows, task -> the joined response frame, n unmatched rows).

    The frames are returned alongside the rows because both breakdowns need the joined
    responses and re-reading the tree per breakdown would let the two drift.
    """
    index = ec.query_metadata(corpus_dir)
    rows: list[dict] = []
    frames: dict[str, list[pd.DataFrame]] = {task: [] for task in ec.TASKS}
    unmatched = 0

    for programme in ec.programmes(exports):
        for task in ec.TASKS:
            frame = ec.submitted(ec.read_task(exports, programme, task))
            if frame.empty:
                continue
            joined, n_unmatched = ec.join_query_meta(frame, task, index)
            unmatched += n_unmatched
            joined = joined.assign(programme=programme, task=task)
            frames[task].append(joined)

            for record_uuid, group in joined.groupby("record_uuid", sort=True):
                first = group.iloc[0]
                rows.append(
                    {
                        "programme": programme,
                        "task": task,
                        "record_uuid": record_uuid,
                        "query_id": first["query_id"],
                        "language": first.get("language", ""),
                        **{column: first[column] for column in ec.QUERY_META},
                        "n_responses": len(group),
                        "n_annotators": group["annotator_id"].nunique(),
                        # True only when every row of the record is calibration, matching
                        # the grain of the flag: for retrieval a panel can be mixed, and
                        # calling such a record "calibration" would overstate the
                        # overlapped set.
                        "calibration": bool(group["calibration"].astype(bool).all()),
                    }
                )

    combined = {
        task: pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        for task, parts in frames.items()
    }
    return rows, combined, unmatched


def reliability_rows(frames: dict[str, pd.DataFrame], alpha_floor: int) -> list[dict]:
    """Agreement per (facet value, task, label), over the pooled calibration items.

    Pooled ACROSS programmes deliberately. Per programme a facet cell holds one or two
    items and every number would be undefined; pooling is what makes the cut answerable
    at all, at the cost of blending programme effects into the facet estimate.
    """
    alpha_fn, agreement_fn = _iaa_primitives()
    rows: list[dict] = []
    for task in ec.TASKS:
        frame = frames[task]
        if frame.empty:
            continue
        universe = ec.iaa_universe(frame, task)
        # The item key is only unique within a programme, so prefix it before pooling —
        # two programmes' `record_uuid` values could otherwise collide into one item.
        if not universe.empty:
            universe = universe.assign(
                item_key=universe["programme"] + "/" + universe["item_key"]
            )
        shared = ec.multi_annotator_items(universe)
        if shared.empty:
            continue
        for facet in ec.QUERY_FACETS:
            for value, group in shared.groupby(facet, sort=True):
                if not str(value):
                    continue
                n_items = group["item_key"].nunique()
                for label in ec.LABELS[task]:
                    data = _matrix(group, label)
                    agreement = agreement_fn(data)
                    alpha = alpha_fn(data) if n_items >= alpha_floor else float("nan")
                    rows.append(
                        {
                            "facet": facet,
                            "facet_value": value,
                            "task": task,
                            "label": label,
                            "n_items": n_items,
                            "n_annotators": group["annotator_id"].nunique(),
                            "pct_agreement": ""
                            if np.isnan(agreement)
                            else round(float(agreement), 4),
                            "alpha": "" if np.isnan(alpha) else round(float(alpha), 4),
                        }
                    )
    return rows


def rate_rows(frames: dict[str, pd.DataFrame]) -> list[dict]:
    """Label prevalence per (facet value, task, label), over every submitted response.

    Response grain, not item grain: this is "how often did an annotator mark this label
    true for queries of this kind", and it deliberately includes production records, which
    is what gives it a usable n where the calibration-only reliability cut has none.
    """
    rows: list[dict] = []
    for task in ec.TASKS:
        frame = frames[task]
        if frame.empty:
            continue
        for facet in ec.QUERY_FACETS:
            for value, group in frame.groupby(facet, sort=True):
                if not str(value):
                    continue
                for label in ec.LABELS[task]:
                    values = group[label].dropna()
                    if values.empty:
                        continue
                    n_true = int(values.astype(bool).sum())
                    rows.append(
                        {
                            "facet": facet,
                            "facet_value": value,
                            "task": task,
                            "label": label,
                            "n_responses": len(values),
                            "n_true": n_true,
                            "rate_true": round(n_true / len(values), 4),
                        }
                    )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ec.add_common_args(ap)
    ap.add_argument(
        "--corpus-dir",
        type=Path,
        default=None,
        help="Directory holding the curated corpus JSONL (default: resolved per host).",
    )
    ap.add_argument(
        "--alpha-floor",
        type=int,
        default=10,
        help=(
            "Minimum items in a facet cell before an alpha is written (default: 10). "
            "Below it the point estimate is dominated by resampling noise."
        ),
    )
    args = ap.parse_args()

    exports = ec.resolve_exports(args.exports)
    corpus_dir = ec.resolve_corpus_dir(args.corpus_dir)

    rows, frames, unmatched = join_rows(exports, corpus_dir)
    if unmatched:
        raise SystemExit(
            f"{unmatched} annotated row(s) did not match any curated query. The export "
            f"tree and the corpus pin describe different runs; joining them anyway would "
            f"attribute annotations to queries that did not produce them."
        )

    reliability = reliability_rows(frames, args.alpha_floor)
    rates = rate_rows(frames)

    out_dir = ws.stage_report_dir("eval", args.out_dir) / "human-annotation"
    corpus_inputs = sorted(corpus_dir.glob(f"*{ec.CURATED_SUFFIX}"))
    inputs = corpus_inputs + ec.export_inputs(exports, include_iaa=False)

    def prov(**extra):
        return ws.provenance(
            script="scripts/eval/annotation_query_join.py",
            inputs=inputs,
            exports_tree=str(exports),
            corpus_dir=str(corpus_dir),
            excluded_programmes=sorted(ec.EXCLUDED_PROGRAMMES),
            join_key="query text (retrieval, generation) / answer text (grounding)",
            **extra,
        )

    ws.write_csv(
        out_dir / "annotation_query_join.csv",
        rows,
        columns=JOIN_COLUMNS,
        prov=prov(
            grain="programme x task x record_uuid", population="submitted responses"
        ),
    )
    ws.write_csv(
        out_dir / "reliability_by_query_facet.csv",
        reliability,
        columns=RELIABILITY_COLUMNS,
        prov=prov(
            grain="facet value x task x label",
            population="calibration items with >=2 annotators, pooled across programmes",
            alpha_floor=args.alpha_floor,
            facets=list(ec.QUERY_FACETS),
        ),
    )
    ws.write_csv(
        out_dir / "label_rates_by_query_facet.csv",
        rates,
        columns=RATE_COLUMNS,
        prov=prov(
            grain="facet value x task x label",
            population="every submitted response, pooled across programmes",
            facets=list(ec.QUERY_FACETS),
        ),
    )

    print(
        f"wrote {out_dir}/annotation_query_join.csv ({len(rows)} records), "
        f"reliability_by_query_facet.csv ({len(reliability)} rows), "
        f"label_rates_by_query_facet.csv ({len(rates)} rows)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
