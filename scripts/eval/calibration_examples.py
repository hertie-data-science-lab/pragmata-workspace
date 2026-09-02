#!/usr/bin/env python3
"""Worked calibration items — where annotators agreed, and where they split.

An appendix exhibit rather than a measurement: it shows what the alphas in
`iaa/report.json` were computed over, by pulling a few real calibration items per
programme x task with every annotator's labels side by side.

  calibration_examples.csv   one row per (example, annotator)
  calibration-examples.md    the same items rendered with their text

Items are drawn from exactly the population every published IAA number describes
(`ec.iaa_universe`), restricted to those at least two annotators actually saw, so an
example is always attributable to the report's own figures.

Selection is deterministic, not random — a re-run of the same freeze reproduces the same
exhibit. Agreement examples are the first N by item key. Disagreement examples span the
range instead: the least-split item and the most-split one, so the appendix shows a
marginal call beside a stark one rather than two of the same kind.

Usage:
  scripts/eval/calibration_examples.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))

import eval_common as ec
import workspace as ws

# Every text column any task carries, under its own name. A row fills only the pair its
# task uses (ec.TEXT_COLUMNS); the rest stay blank, which is more legible than a generic
# text_a / text_b that means a different thing per row.
TEXT_COLUMNS = ["query", "chunk", "answer", "context_set"]

# The union of all three tasks' labels, in task order. Blank where the label does not
# apply to the row's task.
ALL_LABELS = [label for task in ec.TASKS for label in ec.LABELS[task]]

COLUMNS = [
    "programme",
    "task",
    "agreement_class",
    "example_rank",
    "record_uuid",
    "chunk_id",
    "query_id",
    "intent",
    "query_task",
    "difficulty",
    "n_annotators",
    "n_split_labels",
    "split_labels",
    "annotator_label",
    "annotator_id",
    *ALL_LABELS,
    *TEXT_COLUMNS,
    "notes",
]


def split_labels(group: pd.DataFrame, task: str) -> list[str]:
    """Labels this item's annotators did not all give the same value for.

    `nunique` drops NaN, so an annotator who left one label blank does not by itself
    create a split — the item is only split where two annotators recorded different
    values, which is what disagreement means.
    """
    return [label for label in ec.LABELS[task] if group[label].nunique(dropna=True) > 1]


def select(
    items: list[tuple[str, pd.DataFrame, list[str]]], per_cell: int
) -> list[tuple]:
    """Up to `per_cell` disagreement items spanning least-split to most-split.

    Sorted by split count then item key, then taken from both ends inward. With
    per_cell=2 that is the mildest and the starkest disagreement in the cell; with 1 it
    is the mildest, which is the harder case to dismiss as an outlier.
    """
    ordered = sorted(items, key=lambda t: (len(t[2]), t[0]))
    picked: list[tuple] = []
    low, high = 0, len(ordered) - 1
    while len(picked) < per_cell and low <= high:
        picked.append(ordered[low])
        low += 1
        if len(picked) < per_cell and low <= high:
            picked.append(ordered[high])
            high -= 1
    return picked


def examples_for(
    frame: pd.DataFrame, programme: str, task: str, per_cell: int
) -> list[dict]:
    """Rows for one programme x task cell, agreement examples first."""
    shared = ec.multi_annotator_items(ec.iaa_universe(frame, task))
    if shared.empty:
        return []

    # Annotator letters are assigned once per cell, from the sorted UUIDs, so "B" means
    # the same person across every example in the cell and a reader can follow one
    # annotator down the appendix.
    letters = {
        annotator: chr(ord("A") + i)
        for i, annotator in enumerate(sorted(shared["annotator_id"].unique()))
    }

    unanimous: list[tuple] = []
    split: list[tuple] = []
    for item_key, group in shared.groupby("item_key", sort=True):
        splits = split_labels(group, task)
        (split if splits else unanimous).append((item_key, group, splits))

    chosen = [
        ("agreement", item) for item in sorted(unanimous, key=lambda t: t[0])[:per_cell]
    ]
    chosen += [("disagreement", item) for item in select(split, per_cell)]

    rows: list[dict] = []
    for rank, (agreement_class, (_, group, splits)) in enumerate(chosen, start=1):
        first = group.iloc[0]
        for _, response in group.sort_values("annotator_id").iterrows():
            rows.append(
                {
                    "programme": programme,
                    "task": task,
                    "agreement_class": agreement_class,
                    # Restarts at 1 within each class, so "disagreement example 2" is a
                    # stable reference in the report text.
                    "example_rank": rank
                    if agreement_class == "agreement"
                    else rank - len([c for c, _ in chosen if c == "agreement"]),
                    "record_uuid": first["record_uuid"],
                    "chunk_id": first["chunk_id"] if ec.has_subrows(task) else "",
                    "query_id": first.get("query_id", ""),
                    "intent": first.get("intent", ""),
                    "query_task": first.get("query_task", ""),
                    "difficulty": first.get("difficulty", ""),
                    "n_annotators": group["annotator_id"].nunique(),
                    "n_split_labels": len(splits),
                    "split_labels": " ".join(splits),
                    "annotator_label": letters[response["annotator_id"]],
                    "annotator_id": response["annotator_id"],
                    **{label: response[label] for label in ec.LABELS[task]},
                    **{
                        column: response.get(column, "")
                        for column in ec.TEXT_COLUMNS[task]
                    },
                    "notes": response.get("notes", ""),
                }
            )
    return rows


def coverage_note(counts: list[dict]) -> list[str]:
    """Cells that could not supply both kinds, named rather than silently omitted."""
    gaps = []
    for entry in counts:
        cell = f"{entry['programme']} / {entry['task']}"
        if entry["n_shared"] == 0:
            gaps.append(
                f"- **{cell}** — no calibration item had more than one annotator."
            )
        elif entry["n_unanimous"] == 0:
            gaps.append(
                f"- **{cell}** — every one of its {entry['n_shared']} overlapped items was split; no agreement example exists."
            )
        elif entry["n_split"] == 0:
            gaps.append(
                f"- **{cell}** — all {entry['n_shared']} overlapped items were unanimous; no disagreement example exists."
            )
    return gaps


def _cell(value) -> str:
    """One Markdown table cell of annotator free text.

    A pipe would end the cell and silently shift every column after it, and a newline
    would end the row; both are escaped rather than stripped so the note still reads as
    the annotator wrote it. An absent note renders as a dash, not the string "nan".
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "—"
    text = str(value).replace("|", "\\|").replace("\n", " ").strip()
    return text or "—"


def render(rows: list[dict], counts: list[dict], max_chars: int, exports: Path) -> str:
    """The appendix Markdown: one section per programme, one subsection per task."""
    frame = pd.DataFrame(rows)
    out = [
        "# Appendix: worked calibration examples",
        "",
        (
            "Real calibration items with every annotator's labels side by side — what the "
            "inter-annotator agreement figures were computed over. Drawn from the frozen "
            f"export at `{exports.name}`; annotators are identified by letter, consistent "
            "within a programme and task."
        ),
        "",
        (
            "*Agreement* means all annotators gave the same value for every label of the task; "
            "*disagreement* means they differed on at least one, named under each example."
        ),
        "",
    ]

    gaps = coverage_note(counts)
    if gaps:
        out += ["## Cells with no example", "", *gaps, ""]

    if frame.empty:
        return "\n".join(out) + "\n"

    for programme, by_programme in frame.groupby("programme", sort=True):
        out += [f"## {programme}", ""]
        for task, by_task in by_programme.groupby("task", sort=True):
            out += [f"### {task}", ""]
            for (agreement_class, rank), item in by_task.groupby(
                ["agreement_class", "example_rank"], sort=True
            ):
                first = item.iloc[0]
                out += [f"#### {agreement_class.capitalize()} {rank}", ""]
                meta = [
                    f"`{first['query_id']}`",
                    f"intent: *{first['intent']}*",
                    f"query task: *{first['query_task']}*",
                    f"difficulty: *{first['difficulty']}*",
                ]
                out += [" · ".join(meta), ""]
                if first["split_labels"]:
                    out += [
                        f"**Split on:** {', '.join(first['split_labels'].split())}",
                        "",
                    ]

                for column in ec.TEXT_COLUMNS[task]:
                    text = str(first.get(column) or "").strip()
                    if not text:
                        continue
                    if len(text) > max_chars:
                        text = (
                            text[:max_chars].rstrip()
                            + f"… *[truncated, {len(text)} chars]*"
                        )
                    out += [f"**{column}**", "", "> " + text.replace("\n", "\n> "), ""]

                labels = list(ec.LABELS[task])
                out += ["| annotator | " + " | ".join(labels) + " | notes |"]
                out += ["| --- " * (len(labels) + 2) + "|"]
                for _, response in item.sort_values("annotator_label").iterrows():
                    cells = [str(response[label]) for label in labels]
                    out += [
                        f"| {response['annotator_label']} | "
                        + " | ".join(cells)
                        + f" | {_cell(response.get('notes'))} |"
                    ]
                out += [""]
    return "\n".join(out) + "\n"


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
        "--per-cell",
        type=int,
        default=2,
        help="Examples of each kind per programme x task (default: 2).",
    )
    ap.add_argument(
        "--max-chars",
        type=int,
        default=1500,
        help="Truncate each text block in the Markdown at this length (default: 1500).",
    )
    args = ap.parse_args()

    exports = ec.resolve_exports(args.exports)
    corpus_dir = ec.resolve_corpus_dir(args.corpus_dir)
    index = ec.query_metadata(corpus_dir)

    rows: list[dict] = []
    counts: list[dict] = []
    for programme in ec.programmes(exports):
        for task in ec.TASKS:
            frame = ec.read_task(exports, programme, task)
            if not frame.empty:
                frame, unmatched = ec.join_query_meta(frame, task, index)
                if unmatched:
                    raise SystemExit(
                        f"{unmatched} {programme}/{task} row(s) matched no curated query; "
                        f"the export tree and the corpus pin describe different runs."
                    )
            shared = (
                ec.multi_annotator_items(ec.iaa_universe(frame, task))
                if not frame.empty
                else pd.DataFrame()
            )
            n_unanimous = n_split = 0
            if not shared.empty:
                for _, group in shared.groupby("item_key"):
                    if split_labels(group, task):
                        n_split += 1
                    else:
                        n_unanimous += 1
            counts.append(
                {
                    "programme": programme,
                    "task": task,
                    "n_shared": n_unanimous + n_split,
                    "n_unanimous": n_unanimous,
                    "n_split": n_split,
                }
            )
            if not frame.empty:
                rows.extend(examples_for(frame, programme, task, args.per_cell))

    out_dir = ws.stage_report_dir("eval", args.out_dir) / "human-annotation"
    corpus_inputs = sorted(corpus_dir.glob(f"*{ec.CURATED_SUFFIX}"))
    ws.write_csv(
        out_dir / "calibration_examples.csv",
        rows,
        columns=COLUMNS,
        prov=ws.provenance(
            script="scripts/eval/calibration_examples.py",
            inputs=corpus_inputs + ec.export_inputs(exports),
            exports_tree=str(exports),
            corpus_dir=str(corpus_dir),
            excluded_programmes=sorted(ec.EXCLUDED_PROGRAMMES),
            grain="example x annotator",
            population="calibration items with >=2 annotators",
            per_cell=args.per_cell,
            selection="agreement: first by item key; disagreement: least- and most-split",
            cell_coverage=counts,
        ),
    )
    (out_dir / "calibration-examples.md").write_text(
        render(rows, counts, args.max_chars, exports), encoding="utf-8"
    )

    n_examples = len(
        {
            (r["programme"], r["task"], r["agreement_class"], r["example_rank"])
            for r in rows
        }
    )
    print(
        f"wrote {out_dir}/calibration_examples.csv ({n_examples} examples, {len(rows)} rows) "
        f"and calibration-examples.md",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
