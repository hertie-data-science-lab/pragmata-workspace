#!/usr/bin/env python3
"""Connect annotated records back to the query that produced them.

The annotation exports carry the query TEXT but no `query_id`, so nothing downstream can
say which querygen scenario an annotation belongs to — which is why `retrieval_manifest.csv`
has to carry its own annotation-coverage columns rather than being joined to. This resolves
the mapping once, for all three tasks:

  annotation_query_join.csv   (programme, task, record_uuid) -> query_id + query metadata

It is an ENABLER, not an analysis. Any cut of the annotations by intent, query task or
difficulty is a join away; none is computed here, because the right statistic to cut
depends on the question being asked and each has its own population and grain.

Usage:
  scripts/eval/annotation_query_join.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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


def join_rows(exports: Path, corpus_dir: Path) -> tuple[list[dict], int]:
    """(join rows, n unmatched rows)."""
    index = ec.query_metadata(corpus_dir)
    rows: list[dict] = []
    unmatched = 0

    for programme in ec.programmes(exports):
        for task in ec.TASKS:
            frame = ec.submitted(ec.read_task(exports, programme, task))
            if frame.empty:
                continue
            joined, n_unmatched = ec.join_query_meta(frame, task, index)
            unmatched += n_unmatched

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

    return rows, unmatched


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ec.add_common_args(ap)
    ap.add_argument(
        "--corpus-dir",
        type=Path,
        default=None,
        help="Directory holding the curated corpus JSONL (default: resolved per host).",
    )
    args = ap.parse_args()

    exports = ec.resolve_exports(args.exports)
    corpus_dir = ec.resolve_corpus_dir(args.corpus_dir)

    rows, unmatched = join_rows(exports, corpus_dir)
    if unmatched:
        raise SystemExit(
            f"{unmatched} annotated row(s) did not match any curated query. The export "
            f"tree and the corpus pin describe different runs; joining them anyway would "
            f"attribute annotations to queries that did not produce them."
        )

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
    print(
        f"wrote {out_dir}/annotation_query_join.csv ({len(rows)} records)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
