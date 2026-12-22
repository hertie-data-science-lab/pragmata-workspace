#!/usr/bin/env python3
"""Audit: can one query sit on both sides of an evaluator's train/test split?

A `record_uuid` identifies a query-answer pair, not a query: it is a content hash over the
query, the answer, the context set and the chunk ids. The single-split training run keeps a
record together - retrieval groups its split on `record_uuid`, and a grounding or generation
item is one record - but nothing keeps a QUERY together. A question the bot answered twice
is two records, and they can land on opposite sides of the split with the same question on
both. This counts how often that is possible.

Per task and programme it reports the queries holding more than one record in that task,
and the items those queries account for. That item count is an upper bound on what
straddles, and it is exact when it is zero. Where it is not zero, the realised number is not
derivable from the staged data: the split is drawn inside tlmtc by a stratifier this
environment does not have, and is only on record in each run's `data/*.parquet`.

Grounding needs care. Its export has no query column, so a grounding record is traced to
its query through its retrieval or generation rows, or through the curated corpus; one that
cannot be traced is counted as such rather than assumed to be alone.

"The same query" above means the same query KEY (ec.query_key), which is also what the
cross-fitting folds are grouped on - so that count cannot say whether the key is good
enough. Four further counts do not go through the key, and with a fold assignment each
says how much of it lies ACROSS folds, which is what a cross-fit can leak through:

- **near-duplicate queries** - pairs of distinct keys whose words (ec.query_words) are
  similar by character-trigram Jaccard, at each of THRESHOLDS. A reworded question, a typo
  or a dropped word is one question to a reader and two to the key;
- **query text, export against corpus** - for records that have both, how many read
  differently, raw and under the key. The folds key a record by its export text where
  the export has one and by its corpus text where it does not;
- **grounding records sharing an answer or a context set** - a grounding item has no query
  in it at all: its text IS the answer and the context set, so two records sharing one
  share model input whatever their queries are;
- **retrieval chunks under more than one query** - the chunk is half of a retrieval
  item's text, and the same chunk is retrieved for many questions.

Prints counts to stdout and writes nothing: no query text, no ids. The assignment is the
committed one for the pinned freeze, or `--folds`; without one the fold columns are blank.

Usage:
  scripts/eval/audit_query_answers.py [--exports TREE] [--corpus-dir DIR] [--folds CSV]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))

import build_folds as bf
import eval_common as ec
import workspace as ws

# Character-trigram Jaccard similarities at which a pair of queries is counted. 0.8 is the
# one to read first: at 0.9 two texts differ by about a word in ten, and from 0.7 down
# templated questions about different things start to pair up. The two lowest are there to
# show how far off the nearest pairs are when the rows above them are empty.
THRESHOLDS = (0.9, 0.8, 0.7, 0.6, 0.5)

COLUMNS = [
    "task",
    "programme",
    "n_items",
    "n_records",
    "n_records_untraced",
    "n_queries",
    "n_queries_multi_record",
    "n_items_in_multi_record_queries",
]


def audit(pooled: dict[str, pd.DataFrame], records: pd.DataFrame) -> pd.DataFrame:
    """One row per task x programme, plus an `all` row per task. Columns: COLUMNS.

    ``records`` is build_folds.record_queries' table. A query counts as multi-record for a
    task when two of its records both have items IN THAT TASK, because that is what one
    task's split can separate; a query answered twice whose two records were annotated for
    different tasks is not a risk to either split. Untraced records are left out of the
    query counts - each would otherwise count as a query of its own and read as "checked,
    and alone" - and reported in their own column.
    """
    by_record = records.set_index("record_uuid")
    rows = []
    for task, frame in pooled.items():
        items = frame.drop_duplicates(subset=list(ec.ITEM_KEYS[task])).assign(
            query_key=lambda d: d["record_uuid"].map(by_record["query_key"]),
            traced=lambda d: d["record_uuid"].map(by_record["key_source"]).ne("record"),
        )
        groups = [(name, part) for name, part in items.groupby("source_domain")]
        for programme, part in [*groups, ("all", items)]:
            traced = part[part["traced"]]
            per_query = traced.groupby("query_key")["record_uuid"].nunique()
            multi = per_query.index[per_query > 1]
            rows.append(
                {
                    "task": task,
                    "programme": programme,
                    "n_items": len(part),
                    "n_records": part["record_uuid"].nunique(),
                    "n_records_untraced": part.loc[
                        ~part["traced"], "record_uuid"
                    ].nunique(),
                    "n_queries": len(per_query),
                    "n_queries_multi_record": len(multi),
                    "n_items_in_multi_record_queries": int(
                        traced["query_key"].isin(multi).sum()
                    ),
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS)


def _across_folds(groups: pd.Series, folds: pd.Series | None) -> pd.Series | None:
    """Per row: does its group (the first argument's value) reach more than one fold?"""
    if folds is None:
        return None
    return folds.groupby(groups).transform("nunique") > 1


def _count(mask: pd.Series | None) -> int | None:
    return None if mask is None else int(mask.sum())


def query_texts(
    pooled: dict[str, pd.DataFrame], corpus: dict[str, str] | None
) -> dict[str, str]:
    """query_key -> the query's words, for every annotated query whose text is known.

    From the retrieval and generation exports, and from the corpus for a grounding record
    in neither. One text per key: texts sharing a key differ in nothing the words keep.
    """
    raw = set(pooled["retrieval"]["query"]) | set(pooled["generation"]["query"])
    if corpus:
        raw |= {
            corpus[record_uuid]
            for record_uuid in set(pooled["grounding"]["record_uuid"])
            if record_uuid in corpus
        }
    texts: dict[str, str] = {}
    for query in sorted(raw):
        texts.setdefault(ec.query_key(query), ec.query_words(query))
    return texts


def trigrams(words: str) -> frozenset[str]:
    padded = f" {words} "
    return frozenset(padded[at : at + 3] for at in range(len(padded) - 2))


def similar_pairs(texts: dict[str, str], floor: float) -> list[tuple[str, str, float]]:
    """Every pair of keys whose texts have trigram Jaccard similarity >= ``floor``.

    All pairs are compared; sorting by size only lets the inner loop stop once the other
    text is too long to reach the floor (Jaccard is at most the ratio of the two sizes).
    """
    grams = sorted(
        ((key, trigrams(words)) for key, words in texts.items()),
        key=lambda item: (len(item[1]), item[0]),
    )
    pairs = []
    for at, (one, mine) in enumerate(grams):
        for other, theirs in grams[at + 1 :]:
            if len(mine) < floor * len(theirs):
                break
            shared = len(mine & theirs)
            if shared and shared / (len(mine) + len(theirs) - shared) >= floor:
                pairs.append((one, other, shared / (len(mine) + len(theirs) - shared)))
    return pairs


def near_duplicates(
    texts: dict[str, str], key_fold: dict[str, int] | None = None
) -> pd.DataFrame:
    """One row per threshold: pairs of near-duplicate queries, and how many cross folds.

    Columns: ``threshold, n_pairs, n_queries, n_pairs_across_folds,
    n_queries_across_folds`` - the last two None without an assignment. A pair is across
    folds when its two queries are in different folds; a query is counted there when it
    has at least one near-duplicate in another fold.
    """
    pairs = similar_pairs(texts, min(THRESHOLDS))
    rows = []
    for threshold in THRESHOLDS:
        kept = [(a, b) for a, b, similarity in pairs if similarity >= threshold]
        row = {
            "threshold": threshold,
            "n_pairs": len(kept),
            "n_queries": len({key for pair in kept for key in pair}),
            "n_pairs_across_folds": None,
            "n_queries_across_folds": None,
        }
        if key_fold is not None:
            across = [(a, b) for a, b in kept if key_fold[a] != key_fold[b]]
            row["n_pairs_across_folds"] = len(across)
            row["n_queries_across_folds"] = len({k for pair in across for k in pair})
        rows.append(row)
    return pd.DataFrame(rows)


def shared_text(
    pooled: dict[str, pd.DataFrame], record_fold: pd.Series | None = None
) -> pd.DataFrame:
    """Grounding records sharing an answer, or a context set, with another record.

    One row per column: ``column, n_records, n_groups, n_groups_across_folds,
    n_records_across_folds``. ``record_fold`` maps record_uuid to fold; without it the
    last two are None.
    """
    records = pooled["grounding"].drop_duplicates("record_uuid")
    folds = None if record_fold is None else records["record_uuid"].map(record_fold)
    rows = []
    for column in ("answer", "context_set"):
        shared = records.duplicated(subset=column, keep=False)
        across = _across_folds(records[column], folds)
        rows.append(
            {
                "column": column,
                "n_records": int(shared.sum()),
                "n_groups": int(records.loc[shared, column].nunique()),
                "n_groups_across_folds": (
                    None
                    if across is None
                    else int(records.loc[shared & across, column].nunique())
                ),
                "n_records_across_folds": _count(across),
            }
        )
    return pd.DataFrame(rows)


def chunk_reuse(
    pooled: dict[str, pd.DataFrame],
    record_key: pd.Series,
    record_fold: pd.Series | None = None,
) -> dict[str, int | None]:
    """Retrieval chunks that sit under more than one query, and across folds.

    A chunk is named by its TEXT, which is what the model reads; `chunk_id` is not an
    identity for it (one id names several texts in the export). An item is a (record,
    chunk) pair, and ``n_items_across_folds`` is the items whose chunk text is also in an
    item of another fold - the retrieval items a fold model has seen half the input of.
    ``record_key`` maps record_uuid to query key; without ``record_fold`` the two fold
    counts are None.
    """
    items = pooled["retrieval"].drop_duplicates(list(ec.ITEM_KEYS["retrieval"]))
    queries = items["record_uuid"].map(record_key)
    folds = None if record_fold is None else items["record_uuid"].map(record_fold)
    several = queries.groupby(items["chunk"]).transform("nunique") > 1
    across = _across_folds(items["chunk"], folds)
    return {
        "n_items": len(items),
        "n_chunks": int(items["chunk"].nunique()),
        "n_chunks_several_queries": int(items.loc[several, "chunk"].nunique()),
        "n_items_several_queries": int(several.sum()),
        "n_chunks_across_folds": (
            None if across is None else int(items.loc[across, "chunk"].nunique())
        ),
        "n_items_across_folds": _count(across),
    }


def verdict(table: pd.DataFrame) -> list[str]:
    """What the counts say about the single-split configuration, one line per task."""
    lines = []
    for row in table[table["programme"] == "all"].itertuples():
        if row.n_queries_multi_record == 0:
            claim = (
                f"no query KEY holds two records among the {row.n_queries} traced, so "
                "no two items of one key can sit on both sides of the split. That is "
                "exact for questions the key merges and says nothing about reworded "
                "ones - see the near-duplicate counts"
            )
        else:
            claim = (
                f"{row.n_queries_multi_record} of {row.n_queries} traced queries hold "
                f"more than one record; at most {row.n_items_in_multi_record_queries} "
                f"of {row.n_items} items straddle, and the realised number needs the "
                "run's data/*.parquet"
            )
        if row.n_records_untraced:
            claim += (
                f". {row.n_records_untraced} record(s) could not be traced to a query "
                "and are NOT covered by that statement"
            )
        lines.append(f"{row.task}: {claim}.")
    return lines


def _table(frame: pd.DataFrame) -> str:
    """A counts table for stdout, with `-` where there was no assignment to count by."""
    shown = frame.astype(object).where(frame.notna(), "-")
    return "\n".join(f"  {line}" for line in shown.to_string(index=False).splitlines())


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
            "Directory holding the curated *_combined.curated.jsonl files, read to trace "
            "a grounding record to its query and to check the export's query text "
            "(default: data/publikationsbot/, falling back to "
            "data/transfer/publikationsbot/)."
        ),
    )
    parser.add_argument(
        "--folds",
        type=Path,
        default=None,
        help=(
            "Fold assignment to count across (default: the committed one, for the "
            "pinned freeze; none for any other tree)."
        ),
    )
    parser.add_argument(
        "--rep",
        type=int,
        default=0,
        help="Which repetition of the assignment to count across (default: 0, the primary).",
    )
    args = parser.parse_args()

    exports = ec.resolve_exports(args.exports)
    canonical = ec.is_canonical_exports(exports)
    pooled = ec.pool_submitted(exports)
    # The same rule build_folds.py applies: the default corpus belongs to the pinned
    # freeze and is never assumed to belong to another tree.
    corpus: dict[str, str] = {}
    if canonical or args.corpus_dir is not None:
        corpus = bf.corpus_queries(ec.resolve_corpus_dir(args.corpus_dir))
    records = bf.record_queries(pooled, corpus)

    folds_path = args.folds
    if folds_path is None and canonical and ec.FOLDS_CSV.exists():
        folds_path = ec.FOLDS_CSV
    record_fold = key_fold = None
    if folds_path is not None:
        # load_folds refuses an assignment keyed under another key version, and the
        # export hash one built from another export - so the counts are about THIS
        # export's folds, and every record below has one.
        folds, sidecar = ec.load_folds(folds_path, args.rep)
        if sidecar.get("export_sha256") != ec.export_sha256(exports):
            raise SystemExit(
                f"{folds_path} was not built from the export at {exports}: it records "
                f"export_sha256\n  {sidecar.get('export_sha256')}, and this tree's files "
                f"hash to {ec.export_sha256(exports)}.\n  Name the assignment built "
                "from this tree with --folds."
            )
        record_fold = folds.set_index("record_uuid")["fold"]
        key_fold = dict(zip(folds["query_key"], folds["fold"]))

    table = audit(pooled, records)
    across = records[records["key_source"] != "record"]
    per_query = across.groupby("query_key")["record_uuid"].nunique()
    texts = query_texts(pooled, corpus)
    agreement = bf.query_text_agreement(pooled, corpus)

    print(table.to_string(index=False))
    print()
    print(
        f"Across tasks: {int((per_query > 1).sum())} of {len(per_query)} traced queries "
        "hold more than one record."
    )
    print()
    print("Single-split configuration (retrieval grouped on record_uuid; grounding and")
    print("generation split per item, which is per record):")
    for line in verdict(table):
        print(f"  {line}")
    print()
    print(
        f"Counts that do not go through the query key (version {ec.QUERY_KEY_VERSION}). "
        + (
            f"Across folds: by repetition {args.rep} of the assignment with sha256 "
            f"{ws.sha256_file(folds_path)[:12]}."
            if folds_path is not None
            else "No fold assignment was read, so the fold columns are blank."
        )
    )
    print()
    print(
        f"Near-duplicate queries, among {len(texts)} distinct keys with known text "
        "(character-trigram Jaccard\non the query's words; an untraced record has no "
        "text and is not covered):"
    )
    print(_table(near_duplicates(texts, key_fold)))
    print()
    print(
        "Query text, export against corpus: "
        f"{agreement['n_records_in_export_and_corpus']} record(s) have both; "
        f"{agreement['n_records_raw_text_differs']} differ as raw text, "
        f"{agreement['n_records_query_key_differs']} differ under the key."
        + ("" if corpus else " (No corpus was read.)")
    )
    print()
    print("Grounding records sharing text with another record:")
    print(_table(shared_text(pooled, record_fold)))
    print()
    print("Retrieval chunks, by chunk text, and those under more than one query:")
    reuse = chunk_reuse(
        pooled, records.set_index("record_uuid")["query_key"], record_fold
    )
    print(_table(pd.DataFrame([reuse])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
