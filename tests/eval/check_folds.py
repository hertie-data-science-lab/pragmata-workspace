#!/usr/bin/env python3
"""Checks for the cross-fitting folds, on synthetic data. Plain asserts, no pytest.

  PRAGMATA_EVAL_SRC=<pragmata checkout>/src .venv/bin/python tests/eval/check_folds.py

One `ok` line per check on stdout; the scripts' own progress goes to stderr.

Needs what the eval scripts themselves need - the workspace venv and the pragmata eval pin,
because item labels are consolidated by pragmata's own code - and nothing else: no export,
no GPU. Every row is generated here, so nothing in this file is annotation data.

The staging and run checks write under a scratch directory inside data/ (gitignored, removed
afterwards) and point the scripts' path constants at it, so nothing real is read or
overwritten. Training and prediction run for real up to the tlmtc call - pragmata's settings,
its frame validation and its transforms included - where a stand-in takes over and asserts
what tlmtc would have been handed. What a GPU run still has to show is listed in
docs/synthetic-evaluators.md.

The synthetic export is built to contain the cases the fold builder exists for: a query
with two different bot answers (two `record_uuid`s), grounding records whose query was
annotated in no other task and is only reachable through the corpus, labels rare enough
that a careless split leaves a fold without one class, and labels so rare that no split
could avoid it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

import audit_query_answers as aq
import build_folds as bf
import eval_common as ec
import predict_evaluators as pe
import train_evaluators as te
import workspace as ws

K = 5
SEED = 42
PROGRAMMES = {"alpha": 60, "beta": 47, "gamma": 33}
R = 3
# Two labels that are not trained, pinned to a handful of minority items: (task, label,
# minority class, n items). Far under the reporting floor, so held-out folds lack the class
# - which is reported and fails nothing.
RARE = [
    ("grounding", "support_present", 0, 2),
    ("grounding", "source_cited", 0, 4),
]
# Labels as scarce as they are on the pinned export, for scarce_export. The first and the
# last are trained (ec.TRAINED_LABELS); fabricated_source is not.
SCARCE = [
    ("grounding", "contradicted_claim_present", 1, 12),
    ("grounding", "fabricated_source", 1, 4),
    ("generation", "unsafe_content", 1, 4),
]


def _uuid(*parts: object) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def synthetic_export() -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Pooled per-task frames in the export's shape, and record_uuid -> query for all of it."""
    rng = np.random.default_rng(7)
    rows: dict[str, list[dict]] = {task: [] for task in ec.TASKS}
    corpus: dict[str, str] = {}

    def add_item(task: str, programme: str, record_uuid: str, query: str, extra: dict):
        n_annotators = int(rng.choice([1, 1, 2, 3]))
        truth = {label: bool(rng.random() < 0.4) for label in ec.LABELS[task]}
        for annotator in range(n_annotators):
            labels = {
                label: value if rng.random() < 0.8 else not value
                for label, value in truth.items()
            }
            row = {
                "record_uuid": record_uuid,
                "annotator_id": f"annotator-{annotator}",
                "response_status": "submitted",
                "calibration": n_annotators > 1,
                "source_domain": programme,
                **extra,
                **labels,
            }
            if task != "grounding":
                row["query"] = query
            rows[task].append(row)

    for programme, n_queries in PROGRAMMES.items():
        for i in range(n_queries):
            query = f"Frage {i} zu {programme}?"
            first = _uuid(programme, i, "a")
            # Every tenth query was answered twice: the second answer is a second record,
            # which the generation and grounding rows carry. Where such a query has no
            # generation row (i = 5, 25, 45), only the corpus ties its grounding record to
            # the retrieval rows of the same question.
            second = _uuid(programme, i, "b") if i % 10 == 5 else first
            corpus[first] = corpus[second] = query
            in_retrieval = i % 3 != 0
            in_generation = i % 4 != 1
            # i % 12 == 9 puts a query in grounding only - no export row carries its text.
            in_grounding = i % 2 == 1 or not (in_retrieval or in_generation)
            if in_retrieval:
                n_chunks = int(rng.integers(2, 6))
                for rank in range(1, n_chunks + 1):
                    add_item(
                        "retrieval",
                        programme,
                        first,
                        query,
                        {
                            "chunk": f"Abschnitt {rank} von {first[:8]}",
                            "chunk_id": f"{first[:8]}-{rank}",
                            "chunk_rank": rank,
                            "n_retrieved_chunks": n_chunks,
                        },
                    )
            if in_generation:
                add_item(
                    "generation",
                    programme,
                    second,
                    query,
                    {"answer": f"A {second[:8]}"},
                )
            if in_grounding:
                add_item(
                    "grounding",
                    programme,
                    second,
                    query,
                    {"answer": f"A {second[:8]}", "context_set": f"K {second[:8]}"},
                )

    pooled = {task: pd.DataFrame(task_rows) for task, task_rows in rows.items()}
    _pin(pooled, RARE)
    return pooled, corpus


def _pin(pooled: dict[str, pd.DataFrame], rare: list[tuple]) -> None:
    """Give each listed label exactly n items of its minority class, in n queries."""
    for task, label, minority, n in rare:
        frame = pooled[task]
        records = frame["record_uuid"].drop_duplicates()
        chosen = records.iloc[np.linspace(0, len(records) - 1, n).astype(int)]
        frame[label] = frame["record_uuid"].isin(chosen) == bool(minority)


def scarce_export(pooled: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """The same export with three labels as scarce as the pinned export has them.

    Four positives of a trained label cannot reach five held-out folds, so no draw of it
    can be trained."""
    scarce = {task: frame.copy() for task, frame in pooled.items()}
    _pin(scarce, SCARCE)
    return scarce


REFUSED_LABEL = ("generation", "unsafe_content")
N_REFUSED_POSITIVES = 12


def refused_first_draw(pooled: dict[str, pd.DataFrame], corpus) -> dict:
    """The same export with one trained label arranged so that the plain deal is refused.

    Its twelve positive items all lie outside the last fold of repetition 0's first draw,
    so that fold's held-out file would lack the class. Twelve is enough for a later draw
    to reach every fold."""
    task, label = REFUSED_LABEL
    records = bf.record_queries(pooled, corpus)
    programme = records.drop_duplicates("query_key").set_index("query_key")["programme"]
    fold = records.set_index("record_uuid")["query_key"].map(
        bf.assign_folds(programme, K, SEED)
    )
    frame = pooled[task]
    outside = sorted(set(frame["record_uuid"][frame["record_uuid"].map(fold) != K - 1]))
    chosen = outside[:: len(outside) // N_REFUSED_POSITIVES][:N_REFUSED_POSITIVES]
    return {**pooled, task: frame.assign(**{label: frame["record_uuid"].isin(chosen)})}


def untrained_changed(pooled: dict[str, pd.DataFrame], change) -> dict:
    """The same export with every label that is NOT trained put through ``change``."""
    changed = {}
    for task, frame in pooled.items():
        untrained = [
            label for label in ec.LABELS[task] if label not in ec.TRAINED_LABELS[task]
        ]
        changed[task] = frame.assign(
            **{label: change(frame[label]) for label in untrained}
        )
    return changed


def write_export_tree(pooled: dict[str, pd.DataFrame], root: Path) -> None:
    """The pooled frames as an export tree: <programme>/<task>.csv, plus one discarded row."""
    for programme in PROGRAMMES:
        (root / programme).mkdir(parents=True)
        for task, frame in pooled.items():
            part = frame[frame["source_domain"] == programme].drop(
                columns="source_domain"
            )
            if task == "retrieval":
                discarded = part.iloc[[0]].assign(
                    response_status="discarded", annotator_id="annotator-9"
                )
                discarded[list(ec.LABELS[task])] = np.nan
                part = pd.concat([part, discarded.astype(object)], ignore_index=True)
            part.to_csv(root / programme / f"{task}.csv", index=False)


def built(pooled, corpus, k=K, seed=SEED, repetitions=R) -> dict:
    return bf.build(
        pooled,
        bf.record_queries(pooled, corpus),
        k=k,
        seed=seed,
        repetitions=repetitions,
    )


def _fold_columns(repetitions=R) -> list[str]:
    return [ec.fold_column(rep) for rep in range(repetitions)]


def check_query_key() -> None:
    base = ec.query_key("Wie hoch ist die Quote?")
    assert base == ec.query_key("  wie  HOCH ist\tdie\u00a0Quote?\n"), "case/whitespace"
    assert ec.query_key("ﬁnanzen") == ec.query_key("finanzen"), "NFKC"
    assert ec.query_key("Straße") == ec.query_key("STRASSE"), "casefold"
    assert len(base) == 64 and int(base, 16) >= 0
    # Every way one question was found to come back as two under the first key.
    same = {
        "no question mark": "Wie hoch ist die Quote",
        "space before the mark": "Wie hoch ist die Quote ?",
        "zero-width space": "Wie hoch\u200b ist die Quote?",
        "soft hyphen": "Wie hoch ist die Quo\u00adte?",
        "byte-order mark": "\ufeffWie hoch ist die Quote?",
        "quotes": "Wie hoch ist die \u201eQuote\u201c?",
        "dash": "Wie hoch ist die Quote \u2013?",
        "decomposed": unicodedata.normalize("NFD", "Wie hoch ist die Quote?"),
    }
    for how, text in same.items():
        assert ec.query_key(text) == base, how
    umlaut = ec.query_key("Wie hoch ist die Geb\u00fchr f\u00fcr \u00c4rzte & Co?")
    for how, text in {
        "transliterated": "Wie hoch ist die Gebuehr fuer Aerzte & Co?",
        "decomposed umlaut": "Wie hoch ist die Gebu\u0308hr fu\u0308r A\u0308rzte & Co?",
        "escaped": "Wie hoch ist die Geb&uuml;hr f\u00fcr \u00c4rzte &amp; Co?",
        "escaped twice": "Wie hoch ist die Geb\u00fchr f\u00fcr \u00c4rzte &amp;amp; Co?",
        "hyphenated": "Wie hoch ist die Ge-b\u00fchr f\u00fcr \u00c4rzte & Co?",
    }.items():
        assert ec.query_key(text) == umlaut, how
    # It still tells questions apart: another word, another number.
    assert base != ec.query_key("Wie hoch war die Quote?")
    assert ec.query_key("Quote 2023?") != ec.query_key("Quote 2024?")
    # The words the audit compares keep their boundaries; the key does not.
    assert ec.query_words("  Wie hoch\tist die \u201eE-Mail\u201c-Quote?") == (
        "wie hoch ist die e mail quote"
    )
    assert ec.query_key("E-Mail") == ec.query_key("email")


def check_grouping(pooled, corpus, result) -> None:
    assignment = result["assignment"]
    assert list(assignment.columns) == [*ec.FOLD_ID_COLUMNS, *_fold_columns()]
    assert not assignment["record_uuid"].duplicated().any()
    # Every record of every task is assigned.
    for task, frame in pooled.items():
        assert frame["record_uuid"].isin(assignment["record_uuid"]).all(), task
    # The same query has the same key in every task - including the twice-answered
    # queries, whose retrieval rows and generation rows carry different record_uuids.
    expected_key = {uuid: ec.query_key(query) for uuid, query in corpus.items()}
    assert (
        assignment["record_uuid"].map(expected_key) == assignment["query_key"]
    ).all()
    assert assignment.groupby("query_key")["record_uuid"].nunique().gt(1).any()
    for column in _fold_columns():
        # No query in two folds, in any repetition, whatever the task.
        assert assignment.groupby("query_key")[column].nunique().eq(1).all()
        record_fold = assignment.set_index("record_uuid")[column]
        by_query = {}
        for task in ("retrieval", "generation"):
            frame = pooled[task]
            folds = frame["record_uuid"].map(record_fold)
            for query, fold in zip(frame["query"], folds):
                assert by_query.setdefault(query, fold) == fold, (task, query)
        assert set(assignment[column]) == set(range(K))


def check_untraced_records(pooled, corpus) -> None:
    # Without the corpus, a grounding-only record cannot be traced and is keyed on itself.
    alone = bf.record_queries(pooled)
    with_corpus = bf.record_queries(pooled, corpus)
    assert (alone["key_source"] == "record").sum() > 0
    assert set(with_corpus["key_source"]) == {"export", "corpus"}
    assert with_corpus["query_key"].nunique() < alone["query_key"].nunique()
    assert with_corpus["query_key"].nunique() == sum(PROGRAMMES.values())


def check_corpus_tracing() -> None:
    # A curated record is traced through pragmata's own record identity; one the import
    # contract rejects (no chunks) is skipped, and run_bot.py's extra fields are ignored.
    record = {
        "query": "Wer?",
        "answer": "Niemand.",
        "context_set": "Kontext",
        "language": "de",
        "query_id": "q-1",
        "chunks": [
            {"chunk_id": "c2", "doc_id": "d", "chunk_rank": 2, "text": "t", "score": 1},
            {"chunk_id": "c1", "doc_id": "d", "chunk_rank": 1, "text": "t"},
        ],
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"alpha{ec.CURATED_SUFFIX}"
        rejected = {**record, "query": "Was?", "chunks": []}
        path.write_text(
            json.dumps(record) + "\n" + json.dumps(rejected) + "\n", encoding="utf-8"
        )
        traced = bf.corpus_queries(Path(tmp))
    canonical = "Wer?\x00Niemand.\x00Kontext\x00c1|c2"
    assert traced == {hashlib.sha256(canonical.encode()).hexdigest(): "Wer?"}, traced


def check_audit(pooled, corpus) -> None:
    # As generated, no task holds two records of one query: the twice-answered queries
    # have one record in retrieval and the other in generation and grounding.
    table = aq.audit(pooled, bf.record_queries(pooled, corpus))
    totals = table[table["programme"] == "all"].set_index("task")
    assert (totals["n_queries_multi_record"] == 0).all()
    assert (totals["n_records_untraced"] == 0).all()
    parts = table[table["programme"] != "all"].groupby("task")["n_items"].sum()
    assert parts.to_dict() == totals["n_items"].to_dict()

    # Give two generation queries a second answer each: both are found, with their items.
    extra = pooled["generation"].drop_duplicates("query").iloc[[0, 5]].copy()
    extra["record_uuid"] = [_uuid("second answer", i) for i in range(2)]
    twice = {**pooled, "generation": pd.concat([pooled["generation"], extra])}
    table = aq.audit(twice, bf.record_queries(twice, corpus))
    row = table[(table["task"] == "generation") & (table["programme"] == "all")].iloc[0]
    assert row["n_queries_multi_record"] == 2
    assert row["n_items_in_multi_record_queries"] == 4
    assert any("at most 4" in line for line in aq.verdict(table))

    # Without the corpus the untraceable grounding records are counted, not presumed alone.
    table = aq.audit(pooled, bf.record_queries(pooled))
    row = table[(table["task"] == "grounding") & (table["programme"] == "all")].iloc[0]
    assert row["n_records_untraced"] > 0
    assert row["n_queries"] + row["n_records_untraced"] == row["n_records"]
    assert any("NOT covered" in line for line in aq.verdict(table))

    # What the key cannot see, counted without it. Three questions: a rewording of the
    # first, which the key keeps apart, and one about something else.
    texts = {
        "a": ec.query_words("Wie hoch ist die Quote der Kommunen im Jahr 2023?"),
        "b": ec.query_words("Wie hoch ist die Quote der Kommunen im Jahre 2023"),
        "c": ec.query_words("Welche Massnahmen schlaegt die Studie vor?"),
    }
    assert [{a, b} for a, b, _ in aq.similar_pairs(texts, 0.7)] == [{"a", "b"}]
    assert aq.similar_pairs({"a": texts["a"], "c": texts["c"]}, 0.5) == []
    same_fold = aq.near_duplicates(texts, {"a": 0, "b": 0, "c": 1}).set_index(
        "threshold"
    )
    assert same_fold.loc[0.8, ["n_pairs", "n_queries"]].tolist() == [1, 2]
    assert same_fold.loc[0.8, "n_pairs_across_folds"] == 0
    split = aq.near_duplicates(texts, {"a": 0, "b": 1, "c": 1}).set_index("threshold")
    assert split.loc[0.8, "n_pairs_across_folds"] == 1
    assert split.loc[0.8, "n_queries_across_folds"] == 2
    assert aq.near_duplicates(texts)["n_pairs_across_folds"].isna().all()

    # The export's query text against the corpus': one record reads differently in a way
    # the key absorbs, one in a way it does not.
    sample = pooled["generation"].drop_duplicates("record_uuid").iloc[:3]
    reads = dict(zip(sample["record_uuid"], sample["query"]))
    first, second, third = reads
    agreement = bf.query_text_agreement(
        pooled,
        {first: reads[first], second: f" {reads[second]} ", third: "Etwas anderes?"},
    )
    assert agreement == {
        "n_records_in_export_and_corpus": 3,
        "n_records_raw_text_differs": 2,
        "n_records_query_key_differs": 1,
    }

    # Grounding records sharing a context set, and retrieval chunks under two queries:
    # each counted in all, and across folds once the two are dealt apart.
    grounding = pooled["grounding"].drop_duplicates("record_uuid").iloc[:4].copy()
    grounding["answer"] = [f"Antwort {i}" for i in range(4)]
    grounding["context_set"] = ["derselbe Kontext"] * 2 + ["a", "b"]
    uuids = grounding["record_uuid"].tolist()
    shared = aq.shared_text({"grounding": grounding}).set_index("column")
    assert shared.loc["context_set", ["n_records", "n_groups"]].tolist() == [2, 1]
    assert shared.loc["answer", "n_records"] == 0
    assert shared["n_records_across_folds"].isna().all()
    for folds, n_across in (([0, 0, 1, 1], 0), ([0, 1, 1, 1], 2)):
        shared = aq.shared_text(
            {"grounding": grounding}, pd.Series(folds, index=uuids)
        ).set_index("column")
        assert shared.loc["context_set", "n_records_across_folds"] == n_across
        assert shared.loc["context_set", "n_groups_across_folds"] == n_across // 2

    retrieval = pooled["retrieval"].drop_duplicates(["record_uuid", "chunk_id"])
    two = retrieval["record_uuid"].drop_duplicates().iloc[:2].tolist()
    retrieval = retrieval[retrieval["record_uuid"].isin(two)].copy()
    retrieval["chunk"] = [f"Abschnitt {i}" for i in range(len(retrieval))]
    # One chunk of the second record is the first record's first chunk, word for word.
    retrieval.loc[retrieval.index[-1], "chunk"] = retrieval["chunk"].iloc[0]
    keys = pd.Series(["key one", "key two"], index=two)
    reuse = aq.chunk_reuse({"retrieval": retrieval}, keys)
    assert reuse["n_chunks"] == len(retrieval) - 1
    assert (
        reuse["n_chunks_several_queries"] == 1 and reuse["n_items_several_queries"] == 2
    )
    assert reuse["n_items_across_folds"] is None
    apart = aq.chunk_reuse({"retrieval": retrieval}, keys, pd.Series([0, 1], index=two))
    assert (apart["n_chunks_across_folds"], apart["n_items_across_folds"]) == (1, 2)
    together = aq.chunk_reuse(
        {"retrieval": retrieval}, keys, pd.Series([1, 1], index=two)
    )
    assert (together["n_chunks_across_folds"], together["n_items_across_folds"]) == (
        0,
        0,
    )


def check_determinism(pooled, corpus, result) -> None:
    again = built(pooled, corpus)
    pd.testing.assert_frame_equal(result["assignment"], again["assignment"])
    # Row order must not matter.
    rng = np.random.default_rng(3)
    shuffled = {}
    for task, frame in pooled.items():
        shuffled[task] = frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
    reordered = built(shuffled, corpus)
    pd.testing.assert_frame_equal(result["assignment"], reordered["assignment"])
    other_seed = built(pooled, corpus, seed=SEED + 10)
    for column in _fold_columns():
        assert not result["assignment"][column].equals(other_seed["assignment"][column])


def check_label_independence(pooled, corpus, result) -> None:
    # No draw of the generated export is rejected, so it is the plain deal: every
    # repetition dealt at its own seed, a function of the query key and the programme and
    # of nothing else.
    assert [draw["n_rejected"] for draw in result["draws"]] == [0] * R
    assert [draw["rejected"] for draw in result["draws"]] == [[]] * R
    assert [draw["deal_seed"] for draw in result["draws"]] == result["seeds"]
    assert bf.redraw_labels(result["draws"]) == []
    programme = (
        result["assignment"].drop_duplicates("query_key").set_index("query_key")
    )["programme"]
    for rep in range(R):
        dealt = bf.assign_folds(programme, K, SEED + rep)
        again = bf.assign_folds(programme.iloc[::-1], K, SEED + rep)
        assert dealt.to_dict() == again.to_dict()
        assert (
            result["assignment"]["query_key"].map(dealt)
            == result["assignment"][ec.fold_column(rep)]
        ).all()

    # A label that is not trained has no say at all, whatever it holds - one class only,
    # its opposite, or a handful of positives that no deal could spread over the folds.
    def scarce(column: pd.Series) -> pd.Series:
        return pd.Series(np.arange(len(column)) < 3, index=column.index)

    refused = refused_first_draw(pooled, corpus)
    for name, change in {
        "flipped": lambda column: ~column.astype(bool),
        "all positive": lambda column: column.astype(bool) | True,
        "scarce": scarce,
    }.items():
        for export, expected in ((pooled, result), (refused, built(refused, corpus))):
            changed = untrained_changed(export, change)
            assert not changed["grounding"].equals(export["grounding"]), name
            other = built(changed, corpus)
            pd.testing.assert_frame_equal(
                expected["assignment"], other["assignment"], obj=name
            )
            assert other["draws"] == expected["draws"], name
    assert built(refused, corpus)["draws"][0]["n_rejected"] > 0

    # A trained label can only reject a draw, and it does that by class counts alone.
    # Both classes swapped in every label leaves every count's smaller side as it was.
    flipped = {
        task: frame.assign(
            **{label: ~frame[label].astype(bool) for label in ec.LABELS[task]}
        )
        for task, frame in pooled.items()
    }
    pd.testing.assert_frame_equal(
        result["assignment"], built(flipped, corpus)["assignment"]
    )


def check_redraw(pooled, corpus, result) -> None:
    task, label = REFUSED_LABEL
    assert label in ec.TRAINED_LABELS[task]
    refused = refused_first_draw(pooled, corpus)
    redrawn = built(refused, corpus)
    draws = redrawn["draws"]

    # The plain deal of repetition 0 leaves the last fold without a positive: rejected,
    # and the record says at which seed, for which label and fold, with the counts.
    first = draws[0]["rejected"][0]
    assert first["deal_seed"] == SEED
    assert {
        "rep": 0,
        "task": task,
        "label": label,
        "fold": K - 1,
        "side": "heldout",
        "n_positive": 0,
        "n_negative": int(
            result["counts"]
            .query("rep == 0 and task == @task and label == @label and fold == @K - 1")[
                ["n_positive", "n_negative"]
            ]
            .sum(axis=1)
            .iloc[0]
        ),
    } in first["failing"]
    assert bf.redraw_labels(draws) == [f"{task}/{label}"]

    # Every repetition is the FIRST draw of its own fixed sequence that can be trained:
    # the rejected ones are the seeds before it, in order, each one really untrainable,
    # and the one kept is the plain deal at its seed.
    programme = (
        redrawn["assignment"].drop_duplicates("query_key").set_index("query_key")
    )["programme"]
    record_key = redrawn["assignment"].set_index("record_uuid")["query_key"]
    for rep, draw in enumerate(draws):
        assert draw["rep"] == rep and draw["n_rejected"] == len(draw["rejected"])
        sequence = [SEED + rep + bf.REDRAW_STRIDE * d for d in range(bf.MAX_DRAWS)]
        assert [r["deal_seed"] for r in draw["rejected"]] == sequence[
            : draw["n_rejected"]
        ]
        assert draw["deal_seed"] == sequence[draw["n_rejected"]]
        for rejected in draw["rejected"]:
            folds = bf.assign_folds(programme, K, rejected["deal_seed"])
            counts = bf.fold_class_counts(redrawn["items"], record_key.map(folds), K)
            assert bf.infeasible(counts.assign(rep=rep)) == rejected["failing"]
            assert rejected["failing"]
        kept = bf.assign_folds(programme, K, draw["deal_seed"])
        assert (
            redrawn["assignment"]["query_key"].map(kept)
            == redrawn["assignment"][ec.fold_column(rep)]
        ).all()
    assert redrawn["infeasible"] == []
    trained = redrawn["counts"][redrawn["counts"]["trained"]]
    assert (trained[["n_positive", "n_negative"]].min(axis=1) >= 1).all()
    assert (
        trained[["n_positive_train", "n_negative_train"]].min(axis=1)
        >= bf.MIN_TRAIN_CLASS
    ).all()
    assert not redrawn["assignment"][ec.fold_column(0)].equals(
        result["assignment"][ec.fold_column(0)]
    )

    # A redraw moves the deal and nothing else: the seed the repetition's fold runs are
    # trained at is its nominal one, and the grouping and the stratification hold.
    assert redrawn["seeds"] == [SEED + rep for rep in range(R)]
    assert [draw["training_seed"] for draw in draws] == redrawn["seeds"]
    check_programme_stratification(redrawn)
    assert (
        redrawn["assignment"].groupby("query_key")[_fold_columns()].nunique().eq(1)
    ).all(axis=None)

    # Deterministic: the same export gives the same draws and the same folds, in any row
    # order, and a repetition is still independent of the ones built beside it.
    again = built(refused, corpus)
    pd.testing.assert_frame_equal(redrawn["assignment"], again["assignment"])
    assert again["draws"] == draws
    rng = np.random.default_rng(5)
    shuffled = {
        name: frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
        for name, frame in refused.items()
    }
    reordered = built(shuffled, corpus)
    pd.testing.assert_frame_equal(redrawn["assignment"], reordered["assignment"])
    assert reordered["draws"] == draws
    alone = built(refused, corpus, repetitions=1)
    assert alone["draws"] == draws[:1]
    for rep in range(1, R):
        shifted = built(refused, corpus, seed=SEED + rep, repetitions=1)
        assert shifted["assignment"][ec.fold_column(0)].equals(
            redrawn["assignment"][ec.fold_column(rep)]
        )
        assert shifted["draws"][0]["deal_seed"] == draws[rep]["deal_seed"]
    # One repetition's redraws never land on another repetition's seeds.
    assert bf.REDRAW_STRIDE > R
    tried = [
        seed
        for draw in draws
        for seed in [draw["deal_seed"], *(r["deal_seed"] for r in draw["rejected"])]
    ]
    assert len(tried) == len(set(tried))


def check_class_counts(pooled) -> None:
    # Classes are counted as training will see them: the label columns pragmata's own
    # training transform produces from the same rows, over the trained labels, tie rule
    # and all - not a strict-majority count, which calls every tie negative.
    ec.pragmata_eval()
    from pragmata.core.eval.transforms import build_tlmtc_frame
    from pragmata.core.schemas import eval_input
    from pragmata.core.schemas.annotation_task import Task

    # One grounding item with four responses, where it matters WHICH labels are
    # consolidated together: unsupported_claim_present is tied two against two, and a tie
    # takes the value of the first response that agrees with every label that is not
    # tied. Over the two trained labels that is the first response; over all five it is
    # the second, which says the opposite.
    four = pd.concat([pooled["grounding"].iloc[[0]]] * 4, ignore_index=True).assign(
        record_uuid=_uuid("four responses"),
        annotator_id=[f"annotator-{i}" for i in range(4)],
        support_present=True,
        source_cited=True,
        unsupported_claim_present=[False, True, True, False],
        contradicted_claim_present=[True, True, True, False],
        fabricated_source=[False, True, True, True],
    )
    pooled = {
        **pooled,
        "grounding": pd.concat([pooled["grounding"], four], ignore_index=True),
    }
    tied = bf.item_labels(pooled["grounding"], "grounding").set_index("record_uuid")
    assert tied.loc[_uuid("four responses"), "unsupported_claim_present"] == 0
    over_all = ec.consolidated_items(pooled["grounding"], "grounding").set_index(
        "record_uuid"
    )
    assert over_all.loc[_uuid("four responses"), "unsupported_claim_present"] == 1

    ties_kept_positive = 0
    for task in ec.TASKS:
        trained = list(ec.TRAINED_LABELS[task])
        frame = pooled[task].astype({label: "int64" for label in ec.LABELS[task]})
        full = eval_input.LABEL_COLUMNS_BY_TASK[Task(task)]
        te._narrow_labels(task)
        try:
            seen = build_tlmtc_frame(frame, task=Task(task), mode="train")
        finally:
            eval_input.LABEL_COLUMNS_BY_TASK[Task(task)] = full
        assert [c for c in seen.columns if c.startswith("label_")] == [
            f"label_{label}" for label in trained
        ], task
        keys = list(ec.ITEM_KEYS[task])
        seen = seen.rename(
            columns={
                "split_group": "record_uuid",
                **{f"label_{label}": label for label in trained},
            }
        ).set_index(keys)[trained]
        counted = bf.item_labels(pooled[task], task).set_index(keys)
        pd.testing.assert_frame_equal(
            counted[trained].sort_index(),
            seen.astype("int64").sort_index(),
            check_names=False,
            obj=task,
        )
        strict = frame.groupby(keys)[trained].mean().gt(0.5).astype("int64")
        ties_kept_positive += int(
            (counted[trained].sort_index() != strict.sort_index()).sum().sum()
        )
    assert ties_kept_positive > 0, "the generated export has no tie that matters"


def check_repetitions(pooled, corpus, result) -> None:
    assignment = result["assignment"]
    assert result["seeds"] == [SEED + rep for rep in range(R)]
    # Each repetition is a partition of its own: no two agree.
    for a in range(R):
        for b in range(a + 1, R):
            same = (
                assignment[ec.fold_column(a)] == assignment[ec.fold_column(b)]
            ).mean()
            assert same < 0.5, (a, b, same)
    # A repetition does not depend on how many are built beside it, nor on which they
    # are: repetition r at one seed is repetition 0 at seed + r.
    alone = built(pooled, corpus, repetitions=1)["assignment"]
    assert list(alone.columns) == [*ec.FOLD_ID_COLUMNS, ec.fold_column(0)]
    assert alone[ec.fold_column(0)].equals(assignment[ec.fold_column(0)])
    for rep in range(1, R):
        shifted = built(pooled, corpus, seed=SEED + rep, repetitions=1)["assignment"]
        assert shifted[ec.fold_column(0)].equals(assignment[ec.fold_column(rep)])
    # The counts are kept per repetition and never pooled across them.
    counts = result["counts"]
    assert set(counts["rep"]) == set(range(R))
    assert counts.groupby("rep").size().nunique() == 1


def check_programme_stratification(result) -> None:
    queries = result["assignment"].drop_duplicates("query_key")
    for column in _fold_columns():
        per_fold = pd.crosstab(queries["programme"], queries[column])
        assert per_fold.shape == (len(PROGRAMMES), K)
        spread = per_fold.max(axis=1) - per_fold.min(axis=1)
        assert spread.le(1).all(), per_fold
        # ...and the folds themselves are even, because the deal carries on from one
        # programme to the next.
        sizes = queries[column].value_counts()
        assert sizes.max() - sizes.min() <= 1, sizes


def check_feasibility(pooled, corpus, result) -> None:
    # The generated export can be trained in every fold of every repetition.
    assert result["infeasible"] == [], result["infeasible"]
    labels = result["labels"].set_index(["task", "label"])
    assert labels.loc[("grounding", "support_present"), "n_negative"] == 2
    assert not labels.loc[("grounding", "support_present"), "reported"]
    assert not labels.loc[("grounding", "support_present"), "trained"]
    # What is trained is one table, and the build reads it.
    for task in ec.TASKS:
        of_task = result["labels"][result["labels"]["task"] == task]
        assert (
            tuple(of_task.loc[of_task["trained"], "label"]) == ec.TRAINED_LABELS[task]
        )
    assert ec.TRAINED_LABELS["grounding"] == (
        "unsupported_claim_present",
        "contradicted_claim_present",
    )
    assert all(
        set(ec.TRAINED_LABELS[task]) <= set(ec.LABELS[task]) for task in ec.TASKS
    )
    # tlmtc refuses a task with fewer than two label columns.
    assert all(len(ec.TRAINED_LABELS[task]) >= 2 for task in ec.TASKS)
    assert labels.loc[("retrieval", ec.LABELS["retrieval"][0]), "reported"]
    # Its two rare labels are not trained. Their held-out folds lack a class - two
    # negatives cannot reach five folds - and that is reported, not a failure.
    short = {(row["task"], row["label"]) for row in result["one_class_folds"]}
    assert ("grounding", "support_present") in short
    assert short <= {("grounding", "support_present"), ("grounding", "source_cited")}
    for rep in range(R):
        in_rep = [
            row
            for row in result["one_class_folds"]
            if row["rep"] == rep and row["label"] == "support_present"
        ]
        assert len(in_rep) >= K - 2

    # Counts are items; both sides of a fold add up to the task's items, in every
    # label, fold and repetition.
    counts = result["counts"]
    for task, items in result["items"].items():
        of_task = counts[counts["task"] == task]
        sides = of_task[
            ["n_positive", "n_negative", "n_positive_train", "n_negative_train"]
        ].sum(axis=1)
        assert (sides == len(items)).all(), task
        held_out = of_task.groupby(["rep", "label"])[["n_positive", "n_negative"]]
        assert (held_out.sum().sum(axis=1) == len(items)).all(), task

    # Labels as scarce as the pinned export's. Four positives cannot reach five held-out
    # folds in any draw, so where such a label is trained every draw of every repetition
    # is rejected, nothing is dealt, and the build names what the first, plain deal lacks:
    # the fold, the side and the counts. fabricated_source is just as scarce and not
    # trained, so it fails nothing.
    scarce = built(scarce_export(pooled), corpus)
    pd.testing.assert_frame_equal(scarce["assignment"], result["assignment"])
    for rep, draw in enumerate(scarce["draws"]):
        assert draw["deal_seed"] is None and draw["training_seed"] == SEED + rep
        assert draw["n_rejected"] == len(draw["rejected"]) == bf.MAX_DRAWS
    failing = scarce["infeasible"]
    assert failing == [
        row for draw in scarce["draws"] for row in draw["rejected"][0]["failing"]
    ]
    for rep in range(R):
        held_out = [
            row
            for row in failing
            if (row["rep"], row["task"], row["label"], row["side"])
            == (rep, "generation", "unsafe_content", "heldout")
        ]
        assert held_out and all(row["n_positive"] == 0 for row in held_out)
    assert {row["label"] for row in failing} <= {
        "unsafe_content",
        "contradicted_claim_present",
    }

    # The training side, at its boundary: three of the smaller class pass, two do not.
    # A label that is not trained fails on neither side.
    def one(trained: bool, train: int, held_out: int = 5) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "rep": 1,
                    "task": "generation",
                    "label": "unsafe_content",
                    "trained": trained,
                    "fold": 3,
                    "n_positive": held_out,
                    "n_negative": 40,
                    "n_positive_train": train,
                    "n_negative_train": 160,
                }
            ]
        )

    assert bf.infeasible(one(True, bf.MIN_TRAIN_CLASS)) == []
    assert bf.infeasible(one(True, bf.MIN_TRAIN_CLASS - 1)) == [
        {
            "rep": 1,
            "task": "generation",
            "label": "unsafe_content",
            "fold": 3,
            "side": "training",
            "n_positive": 2,
            "n_negative": 160,
        }
    ]
    assert [row["side"] for row in bf.infeasible(one(True, 9, 0))] == ["heldout"]
    assert bf.infeasible(one(False, 0, 0)) == []
    assert bf.one_class_folds(one(False, 0, 0)) == [
        {"rep": 1, "task": "generation", "label": "unsafe_content", "fold": 3}
    ]


def check_cli(pooled) -> None:
    env = {**os.environ}
    script = str(ROOT / "scripts" / "eval" / "build_folds.py")
    with tempfile.TemporaryDirectory() as tmp:
        exports = Path(tmp) / "exports"
        write_export_tree(pooled, exports)

        # A non-canonical tree may not write the committed assignment.
        committed = ec.FOLDS_CSV.read_bytes() if ec.FOLDS_CSV.exists() else None
        refused = subprocess.run(
            [sys.executable, script, "--exports", str(exports)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert refused.returncode != 0 and "--out-dir" in refused.stderr, refused.stderr
        now = ec.FOLDS_CSV.read_bytes() if ec.FOLDS_CSV.exists() else None
        assert now == committed

        outputs = []
        for name in ("one", "two"):
            out = Path(tmp) / name
            subprocess.run(
                [sys.executable, script, "--exports", str(exports), "--out-dir", out],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            outputs.append(out)
        one, two = (out / "folds.csv" for out in outputs)
        assert one.read_bytes() == two.read_bytes(), "the CLI is not deterministic"

        folds, sidecar = ec.load_folds(one)
        assert sidecar["k"] == K and sidecar["seed"] == SEED
        assert sidecar["repetitions"] == R and sidecar["primary_repetition"] == 0
        assert sidecar["rep_seeds"] == [SEED + rep for rep in range(R)]
        assert [ec.rep_seed(sidecar, rep) for rep in range(R)] == sidecar["rep_seeds"]
        # No draw was rejected, and the record says so: this assignment is label-blind.
        assert sidecar["deal_seeds"] == sidecar["rep_seeds"]
        assert sidecar["n_rejected_draws"] == 0 and sidecar["redraw_labels"] == []
        assert [draw["n_rejected"] for draw in sidecar["draws"]] == [0] * R
        assert sidecar["max_draws"] == bf.MAX_DRAWS
        # One repetition at a time, the primary one unless another is named.
        assert tuple(folds.columns) == ec.FOLD_COLUMNS
        on_disk = pd.read_csv(one, dtype={"record_uuid": str, "query_key": str})
        assert list(on_disk.columns) == [*ec.FOLD_ID_COLUMNS, *_fold_columns()]
        for rep in range(R):
            of_rep = ec.load_folds(one, rep)[0]
            assert of_rep["fold"].equals(on_disk[ec.fold_column(rep)])
        _refuses(lambda: ec.load_folds(one, R), f"there is no repetition {R}")
        assert sidecar["canonical_freeze"] is False and sidecar["freeze_date"] is None
        assert sidecar["n_records"] == len(folds)
        assert sidecar["query_key_sources"].get("record", 0) > 0  # no corpus was given
        assert sidecar["query_key_version"] == ec.QUERY_KEY_VERSION
        assert set(sidecar["query_text_agreement"].values()) == {0}  # nor compared
        # Tied to the export by content: the hash of the files it was built from.
        assert sidecar["export_sha256"] == ec.export_sha256(exports)
        assert ec.export_stamp(exports)["freeze_date"] is None
        report = (outputs[0] / "folds.feasibility.md").read_text()
        assert "NON-CANONICAL" in report and f"## Repetition {R - 1}" in report
        assert "**0 draw(s) rejected.** The partition is label-blind" in report
        assert "| grounding | support_present | no | " in report
        assert len(sidecar["heldout_one_class_folds"]) >= R * (K - 2)

        # Publishable: ids and counts only - no annotator id and no query text anywhere.
        for path in (one, ec.sidecar_path(one), outputs[0] / "folds.feasibility.md"):
            text = path.read_text()
            assert "annotator-" not in text and "Frage" not in text, path.name

        # The audit, end to end, counting across that assignment: counts and nothing
        # else on stdout, for this tree and for no other.
        audit = str(ROOT / "scripts" / "eval" / "audit_query_answers.py")
        ran = subprocess.run(
            [sys.executable, audit, "--exports", str(exports), "--folds", str(one)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert (
            "Across folds: by repetition 0 of the assignment with sha256 "
            f"{sidecar['output_sha256'][:12]}" in ran.stdout
        )
        other = subprocess.run(
            [
                sys.executable,
                audit,
                "--exports",
                str(exports),
                "--folds",
                str(one),
                "--rep",
                str(R - 1),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert f"Across folds: by repetition {R - 1} of the assignment" in other.stdout
        for heading in (
            "Near-duplicate queries",
            "Query text, export against corpus",
            "Grounding records sharing text",
            "Retrieval chunks, by chunk text",
        ):
            assert heading in ran.stdout, heading
        assert "annotator-" not in ran.stdout and "Frage" not in ran.stdout
        blank = subprocess.run(
            [sys.executable, audit, "--exports", str(exports)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        assert "No fold assignment was read" in blank.stdout

        # An assignment keyed under another version of the query key is refused, and so
        # is one from before the version was recorded: a fold is looked up by key.
        for stale in (
            {**sidecar, "query_key_version": ec.QUERY_KEY_VERSION - 1},
            {k: v for k, v in sidecar.items() if k != "query_key_version"},
        ):
            ec.sidecar_path(one).write_text(json.dumps(stale))
            _refuses(lambda: ec.load_folds(one), "was keyed under query key version 1")
        ec.sidecar_path(one).write_text(json.dumps(sidecar))

        # ...and so is one from before the folds were repeated.
        ec.sidecar_path(one).write_text(
            json.dumps({k: v for k, v in sidecar.items() if k != "repetitions"})
        )
        _refuses(lambda: ec.load_folds(one), "holds a single partition")
        ec.sidecar_path(one).write_text(json.dumps(sidecar))

        # A hand-edited assignment is refused: first because it no longer matches its
        # sidecar, and - with the sidecar edited to match - because it splits a query.
        # In any repetition, whichever one is asked for.
        twice = on_disk.groupby("query_key")["record_uuid"].transform("nunique") > 1
        row = on_disk.index[twice][0]
        column = ec.fold_column(R - 1)
        on_disk.loc[row, column] = (on_disk.loc[row, column] + 1) % K
        on_disk.to_csv(one, index=False, lineterminator="\n")
        _refuses(lambda: ec.load_folds(one), "does not match its sidecar")
        sidecar["output_sha256"] = hashlib.sha256(one.read_bytes()).hexdigest()
        ec.sidecar_path(one).write_text(json.dumps(sidecar))
        _refuses(lambda: ec.load_folds(one), f"more than one fold in {column}")
        shutil.rmtree(outputs[1])
        _refuses(lambda: ec.load_folds(two), "no fold assignment")

        # An export whose plain deal the training library would refuse is dealt again,
        # and the rejected draw is recorded and printed: the seed kept, how many draws
        # were rejected, and the label and fold that rejected each.
        refused_tree = Path(tmp) / "refused-exports"
        write_export_tree(refused_first_draw(pooled, None), refused_tree)
        redrawn = subprocess.run(
            [
                sys.executable,
                script,
                "--exports",
                str(refused_tree),
                "--out-dir",
                str(Path(tmp) / "redrawn"),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        _, record = ec.load_folds(Path(tmp) / "redrawn" / "folds.csv")
        rep0 = record["draws"][0]
        assert rep0["n_rejected"] >= 1 and rep0["rejected"][0]["deal_seed"] == SEED
        assert rep0["deal_seed"] == SEED + bf.REDRAW_STRIDE * rep0["n_rejected"]
        assert record["deal_seeds"][0] == rep0["deal_seed"]
        assert record["n_rejected_draws"] == sum(
            draw["n_rejected"] for draw in record["draws"]
        )
        assert record["redraw_labels"] == ["/".join(REFUSED_LABEL)]
        rejecting = rep0["rejected"][0]["failing"][0]
        assert (rejecting["task"], rejecting["label"]) == REFUSED_LABEL
        assert (rejecting["fold"], rejecting["side"]) == (K - 1, "heldout")
        # The seed its fold runs train at is not the seed it was dealt at.
        assert record["rep_seeds"] == [SEED + rep for rep in range(R)]
        assert ec.rep_seed(record, 0) == SEED != record["deal_seeds"][0]
        said = (Path(tmp) / "redrawn" / "folds.feasibility.md").read_text()
        line = (
            f"  - seed {SEED} rejected: fold {K - 1} `generation/unsafe_content` "
            "held-out 0 / "
        )
        assert line in said and line in redrawn.stderr
        assert (
            f"**{record['n_rejected_draws']} draw(s) rejected.** This is the one"
            in said
        )
        assert "`generation/unsafe_content`." in said

        # An export whose trained labels cannot be trained in any draw: the build says
        # which folds, with the counts, exits non-zero and writes nothing.
        scarce_tree = Path(tmp) / "scarce-exports"
        write_export_tree(scarce_export(pooled), scarce_tree)
        failed = subprocess.run(
            [
                sys.executable,
                script,
                "--exports",
                str(scarce_tree),
                "--out-dir",
                str(Path(tmp) / "scarce"),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert failed.returncode != 0
        assert (
            f"repetition(s) 0, 1, 2 cannot be trained in any of {bf.MAX_DRAWS} draws, "
            "so no assignment was written" in failed.stderr
        )
        assert f"NOT DEALT - all {bf.MAX_DRAWS} draws" in failed.stdout
        assert "`generation/unsafe_content`: the held-out fold holds 0 positive" in (
            failed.stderr
        )
        assert "fabricated_source`: the held-out" not in failed.stderr
        assert "## What cannot be trained" in failed.stdout
        assert not (Path(tmp) / "scarce").exists()
        assert "annotator-" not in failed.stdout + failed.stderr
        assert "Frage" not in failed.stdout + failed.stderr


def _write_assignment(
    directory: Path, exports: Path, corpus=None, k=K, seed=SEED, repetitions=R
) -> Path:
    """An assignment for an export tree and the sidecar load_folds needs, built
    in-process. With ``corpus`` every record is traced to its query, as a build on the
    pinned freeze requires. Written whether or not its folds can be trained - which
    `build_folds.py` itself would refuse - so that staging can be shown to refuse too."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "folds.csv"
    pooled = ec.pool_submitted(exports)
    result = bf.build(
        pooled,
        bf.record_queries(pooled, corpus),
        k=k,
        seed=seed,
        repetitions=repetitions,
    )
    result["assignment"].to_csv(path, index=False, lineterminator="\n")
    sidecar = {
        "k": k,
        "seed": seed,
        "repetitions": repetitions,
        "rep_seeds": result["seeds"],
        "deal_seeds": [draw["deal_seed"] for draw in result["draws"]],
        "draws": result["draws"],
        "query_key_version": ec.QUERY_KEY_VERSION,
        **ec.export_stamp(exports),
        "output_sha256": ws.sha256_file(path),
    }
    ec.sidecar_path(path).write_text(json.dumps(sidecar))
    return path


def _item_ids(frame: pd.DataFrame, task: str, tlmtc_shaped: bool = False) -> set:
    """The identities of a frame's items; a tlmtc-shaped retrieval frame names its record
    `split_group`."""
    keys = list(ec.ITEM_KEYS[task])
    if tlmtc_shaped and task == "retrieval":
        keys[0] = "split_group"
    return set(frame[keys].itertuples(index=False, name=None))


def check_fold_staging(exports: Path, folds_path: Path) -> None:
    pool = ec.pool_submitted(exports)
    folds = ec.load_folds(folds_path)[0].set_index("record_uuid")
    labels = {task: bf.item_labels(pool[task], task) for task in ec.TASKS}
    held_out_items = {task: [] for task in ec.TASKS}
    predicted = {task: [] for task in ec.TASKS}

    for fold in range(K):
        assert te.combine_fold(exports, fold, folds_path) == 0
        assert pe.stage_annotated(exports, fold, folds_path) == 0
        for task in ec.TASKS:
            in_fold = pool[task]["record_uuid"].map(folds["fold"]) == fold
            training_path, training_sidecar = te._training_csv(task, fold)
            heldout_path, heldout_sidecar = te._heldout_csv(
                task, fold, training_sidecar
            )
            training = pd.read_csv(training_path)
            heldout = pd.read_csv(heldout_path)

            # The training CSV is exactly the pooled rows outside the fold, export-shaped.
            assert len(training) == int((~in_fold).sum()), (task, fold)
            assert _item_ids(training, task) == _item_ids(pool[task][~in_fold], task)
            assert not set(training["record_uuid"]) & set(
                folds.index[folds["fold"] == fold]
            )
            # The held-out file is exactly the fold's items, tlmtc-shaped, one row each.
            trained = [f"label_{label}" for label in ec.TRAINED_LABELS[task]]
            assert list(heldout.columns[:3]) == ["text", "text_pair", "split_group"]
            assert [c for c in heldout if c.startswith("label_")] == trained
            ids = _item_ids(heldout, task, tlmtc_shaped=True)
            assert len(ids) == len(heldout)
            assert ids == _item_ids(pool[task][in_fold], task), (task, fold)
            assert heldout[trained].isin([0, 1]).all().all()
            assert (heldout[trained].nunique() == 2).all(), "both classes, every label"
            # ...carrying the same consolidated labels the feasibility report counted.
            renamed = heldout.rename(
                columns={"split_group": "record_uuid"} if task == "retrieval" else {}
            )
            merged = renamed.merge(
                labels[task], on=list(ec.ITEM_KEYS[task]), validate="1:1"
            )
            assert len(merged) == len(heldout)
            for label in ec.TRAINED_LABELS[task]:
                assert (merged[f"label_{label}"] == merged[label]).all(), (task, label)
            # Queries never cross the fold; grounding and generation group on the query.
            if task == "retrieval":
                assert "split_group" not in training.columns
            else:
                key = training["record_uuid"].map(folds["query_key"])
                assert (training["split_group"] == key).all()
                assert not set(training["split_group"]) & set(heldout["split_group"])
            for sidecar in (training_sidecar, heldout_sidecar):
                assert sidecar["fold"] == fold and sidecar["k"] == K
                assert sidecar["rep"] == 0 and sidecar["rep_seed"] == SEED
                assert sidecar["folds_sha256"] == ws.sha256_file(folds_path)
                # The generated tree stands where the pinned freeze stands, so it is
                # stamped as the freeze - and by content, not only by date.
                assert sidecar["freeze_date"] == ec.FREEZE_DATE
                assert sidecar["canonical_freeze"] is True
                assert sidecar["export_sha256"] == ec.export_sha256(exports)
            held_out_items[task].append(ids)

            # The fold population is the same items with the labels gone.
            staged_path, staged_sidecar = pe.staged_csv(task, "fold", fold)
            staged = pd.read_csv(staged_path)
            assert staged_sidecar["population"] == "fold"
            assert _item_ids(staged, task) == _item_ids(pool[task][in_fold], task)
            assert not set(staged.columns) & set(ec.LABELS[task])
            predicted[task].append(staged)

    # Over all folds: every item held out exactly once, and the fold populations together
    # are the annotated population.
    assert pe.stage_annotated(exports) == 0
    for task in ec.TASKS:
        sizes = sum(len(ids) for ids in held_out_items[task])
        union = set().union(*held_out_items[task])
        assert sizes == len(union) == len(labels[task]), task
        annotated = pd.read_csv(pe.staged_csv(task, "annotated")[0])
        together = pd.concat(predicted[task])
        assert len(together) == len(annotated)
        assert _item_ids(together, task) == _item_ids(annotated, task)

    # Another repetition is staged beside the primary one, never over it: its own
    # directory, its own partition, its own seed, and the same fold number holds out
    # other queries.
    before = {
        path: ws.sha256_file(path) for path in sorted(te._fold_dir(0, 0).iterdir())
    }
    assert te.combine_fold(exports, 0, folds_path, rep=1) == 0
    assert before == {
        path: ws.sha256_file(path) for path in sorted(te._fold_dir(0, 0).iterdir())
    }
    of_rep = ec.load_folds(folds_path, 1)[0].set_index("record_uuid")
    for task in ec.TASKS:
        in_fold = pool[task]["record_uuid"].map(of_rep["fold"]) == 0
        training_path, training_sidecar = te._training_csv(task, 0, rep=1)
        heldout_path, heldout_sidecar = te._heldout_csv(
            task, 0, training_sidecar, rep=1
        )
        assert training_path.parent == te._fold_dir(1, 0) != te._fold_dir(0, 0)
        ids = _item_ids(pd.read_csv(heldout_path), task, tlmtc_shaped=True)
        assert ids == _item_ids(pool[task][in_fold], task), task
        assert ids != held_out_items[task][0], task
        assert _item_ids(pd.read_csv(training_path), task) == _item_ids(
            pool[task][~in_fold], task
        )
        for sidecar in (training_sidecar, heldout_sidecar):
            assert (sidecar["rep"], sidecar["fold"]) == (1, 0)
            assert sidecar["rep_seed"] == SEED + 1
    # ...and so is its fold population: the same items as that repetition's held-out
    # file, beside the primary repetition's and not over it.
    primary = {
        task: ws.sha256_file(pe.staged_csv(task, "fold", 0)[0]) for task in ec.TASKS
    }
    assert pe.stage_annotated(exports, 0, folds_path, rep=1) == 0
    for task in ec.TASKS:
        in_fold = pool[task]["record_uuid"].map(of_rep["fold"]) == 0
        staged_path, staged_sidecar = pe.staged_csv(task, "fold", 0, rep=1)
        assert staged_path.parent.name == "rep1-fold0"
        assert (staged_sidecar["rep"], staged_sidecar["fold"]) == (1, 0)
        assert staged_sidecar["rep_seed"] == SEED + 1
        assert _item_ids(pd.read_csv(staged_path), task) == _item_ids(
            pool[task][in_fold], task
        )
        assert ws.sha256_file(pe.staged_csv(task, "fold", 0)[0]) == primary[task]
    _refuses(
        lambda: te.combine_fold(exports, 0, folds_path, rep=R),
        f"there is no repetition {R}",
    )


N_UNANNOTATED = 40  # corpus-only queries per programme


def write_corpus(root: Path) -> None:
    """A curated corpus around the synthetic export: every annotated question, plus
    questions nobody annotated, every fourth of those answered twice.

    Its records are new ones - pragmata derives their identity from the text - so they
    meet the assignment through the query, as an unannotated answer to an annotated
    question does.
    """
    root.mkdir(parents=True)
    for programme, n_queries in PROGRAMMES.items():
        queries = [f"Frage {i} zu {programme}?" for i in range(n_queries)]
        queries += [f"Unbefragt {j} zu {programme}?" for j in range(N_UNANNOTATED)]
        queries += [
            f"Unbefragt {j} zu {programme}?" for j in range(0, N_UNANNOTATED, 4)
        ]
        lines = []
        for n, query in enumerate(queries):
            lines.append(
                json.dumps(
                    {
                        "query": query,
                        "answer": f"Antwort {n} ({programme})",
                        "context_set": f"Kontext {n}",
                        "language": "de",
                        "query_id": f"{programme}-{n}",
                        "chunks": [
                            {
                                "chunk_id": f"{programme}-{n}-{rank}",
                                "doc_id": "d",
                                "chunk_rank": rank,
                                "text": f"Abschnitt {rank}",
                            }
                            for rank in (1, 2)
                        ],
                    }
                )
            )
        (root / f"{programme}{ec.CURATED_SUFFIX}").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )


def check_corpus_folds(exports: Path, folds_path: Path) -> None:
    corpus_dir = ws.DATA_DIR / "corpus"
    folds = ec.load_folds(folds_path)[0]
    query_fold = dict(zip(folds["query_key"], folds["fold"]))

    def hashed(query: str, rep: int = 0) -> int:
        """Where a never-annotated query falls: by the repetition's seed and its key."""
        dealt = hashlib.sha256(f"{SEED + rep}\t{ec.query_key(query)}".encode())
        return int(dealt.hexdigest(), 16) % K

    # A listed record keeps its fold whatever its query says; an unlisted answer to a
    # listed question follows the question; anything else is hashed from its query.
    resolve, fields = ec.corpus_fold_resolver(folds_path, 0)
    assert (fields["rep"], fields["rep_seed"]) == (0, SEED)
    row = folds.iloc[0]
    assert resolve(row["record_uuid"], "eine ganz andere Frage") == (
        row["fold"],
        "assignment",
    )
    assert resolve("unlisted", "  FRAGE 3  zu alpha? ") == (
        query_fold[ec.query_key("Frage 3 zu alpha?")],
        "assignment",
    )
    assert resolve("unlisted", "Unbefragt 0 zu alpha?") == (
        hashed("Unbefragt 0 zu alpha?"),
        "hash",
    )
    # Another repetition is another deal of the whole corpus: the listed records by its
    # own column, the never-annotated ones by its own seed.
    other, other_fields = ec.corpus_fold_resolver(folds_path, 1)
    assert (other_fields["rep"], other_fields["rep_seed"]) == (1, SEED + 1)
    of_rep = ec.load_folds(folds_path, 1)[0]
    for record_uuid, fold in zip(of_rep["record_uuid"], of_rep["fold"]):
        assert other(record_uuid, "eine ganz andere Frage") == (fold, "assignment")
    unasked = [f"Unbefragt {i} zu alpha?" for i in range(N_UNANNOTATED)]
    assert all(other("unlisted", q) == (hashed(q, 1), "hash") for q in unasked)
    assert [other("unlisted", q) for q in unasked] != [
        resolve("unlisted", q) for q in unasked
    ]

    assert pe.stage_annotated(exports) == 0  # only so that nothing else is missing
    assert pe.stage_corpus(corpus_dir) == 0
    whole = {t: pd.read_csv(pe.staged_csv(t, "corpus")[0]) for t in ec.TASKS}
    parts = {t: [] for t in ec.TASKS}
    n_hashed = 0
    for fold in range(K):
        assert pe.stage_corpus(corpus_dir, fold, folds_path) == 0
        for task in ec.TASKS:
            path, sidecar = pe.staged_csv(task, "corpus-fold", fold)
            assert path.parent.name == f"rep0-corpus-fold{fold}"
            assert sidecar["population"] == "corpus-fold" and sidecar["fold"] == fold
            assert (sidecar["rep"], sidecar["rep_seed"]) == (0, SEED)
            assert sidecar["folds_sha256"] == ws.sha256_file(folds_path)
            # A corpus share has no export of its own: it carries its assignment's freeze.
            assert sidecar["freeze_date"] == ec.FREEZE_DATE
            assert sidecar["export_sha256"] == ec.export_sha256(exports)
            parts[task].append(pd.read_csv(path))
        # Every row with a query is in the fold its query dictates...
        generation = parts["generation"][-1]
        for query in generation["query"]:
            assert query_fold.get(ec.query_key(query), hashed(query)) == fold, query
        # ...and a record is in one fold in all three tasks, grounding included.
        records = set(generation["record_uuid"])
        assert set(parts["grounding"][-1]["record_uuid"]) == records
        assert set(parts["retrieval"][-1]["record_uuid"]) == records
        assert sidecar["n_records_fold_from_assignment"] + sidecar[
            "n_records_fold_from_hash"
        ] == len(records)
        n_hashed += sidecar["n_records_fold_from_hash"]
    assert n_hashed == len(PROGRAMMES) * (N_UNANNOTATED + N_UNANNOTATED // 4)

    # The K corpus folds are the corpus population, each item once.
    for task in ec.TASKS:
        together = pd.concat(parts[task])
        assert len(together) == len(whole[task]) == len(_item_ids(together, task))
        assert _item_ids(together, task) == _item_ids(whole[task], task)
        assert min(len(part) for part in parts[task]) > 0

    # A share of another repetition is staged beside the primary one's, under its own
    # name, and holds that repetition's fold of the corpus.
    assert pe.stage_corpus(corpus_dir, 0, folds_path, rep=1) == 0
    rep_query_fold = dict(zip(of_rep["query_key"], of_rep["fold"]))
    for task in ec.TASKS:
        path, sidecar = pe.staged_csv(task, "corpus-fold", 0, rep=1)
        assert path.parent.name == "rep1-corpus-fold0"
        assert (sidecar["rep"], sidecar["fold"]) == (1, 0)
        assert sidecar["rep_seed"] == SEED + 1
        primary = pd.read_csv(pe.staged_csv(task, "corpus-fold", 0)[0])
        pd.testing.assert_frame_equal(primary, parts[task][0])
        assert _item_ids(pd.read_csv(path), task) != _item_ids(primary, task)
    for query in pd.read_csv(pe.staged_csv("generation", "corpus-fold", 0, rep=1)[0])[
        "query"
    ]:
        assert rep_query_fold.get(ec.query_key(query), hashed(query, 1)) == 0, query


def _stand_in_tlmtc(calls: dict) -> types.ModuleType:
    """A `tlmtc` that trains and predicts nothing, and checks what it was handed.

    The assertions restate tlmtc 0.4.2's own input contract for a run with a separate test
    file (data_pipeline.split_data, data_contracts.MULTILABEL_SCHEMA): the same ordered
    label columns and text layout on both sides, both classes in every label column, and a
    split_group column that is on both sides or neither and shares no value.
    """

    def label_columns(frame):
        return [c for c in frame.columns if c.startswith("label_")]

    def train_tlmtc(
        labeled_data, *, work_dir, raw_test_csv=None, run_id=None, **kwargs
    ):
        assert isinstance(labeled_data, pd.DataFrame)
        test = None
        if raw_test_csv is None:
            # A single-split run: tlmtc cuts its own test split and invents the run id.
            run_id = f"single-{len(calls.setdefault('single', [])):02d}"
            calls["single"].append(run_id)
        else:
            test = pd.read_csv(raw_test_csv)
            assert label_columns(labeled_data) == label_columns(test)
            assert len(label_columns(test)) >= 2
            for frame in (labeled_data, test):
                assert {"text", "text_pair", "split_group"} <= set(frame.columns)
                assert (frame[label_columns(frame)].nunique() == 2).all()
                assert (
                    frame["split_group"].map(lambda v: isinstance(v, str) and v).all()
                )
            assert not set(labeled_data["split_group"]) & set(test["split_group"])
        assert 0 < kwargs["validation_size"] < 1
        run_dir = Path(work_dir) / "train_outputs" / run_id
        run_dir.mkdir(parents=True)
        # The Trainer state tlmtc leaves beside its checkpoints: an early one and the
        # last, which is the one the best validation value is read from.
        for step, best in ((10, 0.61), (30, 0.74)):
            checkpoint = run_dir / "logs" / f"checkpoint-{step}"
            checkpoint.mkdir(parents=True)
            (checkpoint / "trainer_state.json").write_text(
                json.dumps(
                    {
                        "global_step": step,
                        "epoch": step / 10,
                        "best_metric": best,
                        "best_model_checkpoint": str(
                            run_dir / "logs" / "checkpoint-20"
                        ),
                    }
                )
            )
        calls["train"] = {
            "labeled_data": labeled_data,
            "test": test,
            "run_id": run_id,
            "kwargs": kwargs,
        }
        return types.SimpleNamespace(
            paths=types.SimpleNamespace(run_id=run_id, run_dir=run_dir)
        )

    def predict_tlmtc(unlabeled_data, *, work_dir, run_id, **kwargs):
        assert not label_columns(unlabeled_data)
        out = Path(work_dir) / "prediction_outputs" / run_id
        out.mkdir(parents=True)
        for name in ("probabilities.csv", "predictions.csv"):
            unlabeled_data.to_csv(out / name, index=False)
        calls["predict"] = {"unlabeled_data": unlabeled_data, "run_id": run_id}
        return types.SimpleNamespace(
            paths=types.SimpleNamespace(run_id=run_id, prediction_run_dir=out)
        )

    module = types.ModuleType("tlmtc")
    module.train_tlmtc = train_tlmtc
    module.predict_tlmtc = predict_tlmtc
    return module


def use_stand_in_tlmtc() -> dict:
    """Install the stand-in; returns the dict it records its calls in."""
    calls: dict = {}
    sys.modules["tlmtc"] = _stand_in_tlmtc(calls)
    ec.require_gpu = lambda **_: None  # the stand-in needs none
    return calls


def check_fold_runs(exports: Path, folds_path: Path) -> None:
    calls = use_stand_in_tlmtc()

    for task in ec.TASKS:
        assert te.train(task, fold=1) == 0
        identity = te.fold_run(task, 0, 1, SEED)
        run_id = identity.run_id
        assert run_id == f"{task}-rep0-fold1-s42-c{identity.config_sha256[:8]}"
        handed = calls["train"]
        assert handed["run_id"] == run_id
        # The primary repetition's seed, which is the pinned one, in all three places a
        # seed is read.
        assert SEED == te._task_config(task)["train_kwargs"]["random_seed"] == 42
        assert handed["kwargs"]["random_seed"] == 42
        assert handed["kwargs"]["trainer_args"] == {"seed": 42, "data_seed": 42}
        # What reached tlmtc is the staged pair: the fold's items as the test file, and the
        # remainder's items - consolidated by pragmata on the way - as the training frame.
        heldout = pd.read_csv(te._fold_dir(0, 1) / f"{task}.heldout.csv")
        pd.testing.assert_frame_equal(handed["test"], heldout)
        staged = pd.read_csv(te._fold_dir(0, 1) / f"{task}.csv")
        assert len(handed["labeled_data"]) == len(_item_ids(staged, task))

        record = json.loads(
            (ec.TRAIN_OUTPUTS / run_id / "train_provenance.workspace.json").read_text()
        )
        assert record["run_id"] == run_id and record["fold"] == 1 and record["k"] == K
        assert record["folds_sha256"] == ws.sha256_file(folds_path)
        assert record["seed"] == 42
        assert record["rep"] == 0 and record["rep_seed"] == 42
        assert record["config_sha256"] == identity.config_sha256
        assert record["trained_labels"] == list(ec.TRAINED_LABELS[task])
        assert ec.recorded_fold_run_id(record) == run_id
        assert record["inner_validation"] == {
            "metric": "roc_auc_macro",
            "best": 0.74,
            "best_checkpoint": "checkpoint-20",
            "epochs_run": 3.0,
            "source": "logs/checkpoint-30/trainer_state.json",
        }
        assert record["config"]["train_kwargs"]["run_id"] == run_id
        assert record["config"]["train_kwargs"]["raw_test_csv"].endswith(
            f"rep0-fold1/{task}.heldout.csv"
        )
        assert record["trained_labels"] == list(ec.TRAINED_LABELS[task])
        # A fold is never retrained in place: tlmtc would reuse the old split parquets.
        _refuses(lambda task=task: te.train(task, fold=1), "already exists")

        # Its own fold, predicted by default with the run that held it out.
        final = pe.predict(task, "fold", fold=1, use_cpu=True)
        assert final.name == f"{run_id}-fold" and calls["predict"]["run_id"] == run_id
        assert len(calls["predict"]["unlabeled_data"]) == len(heldout)
        record = json.loads((final / "predict_provenance.workspace.json").read_text())
        assert record["population"] == "fold" and record["evaluator_run_id"] == run_id
        assert record["input_provenance"]["fold"] == 1
        assert record["input_provenance"]["folds_sha256"] == ws.sha256_file(folds_path)
        assert record["input_provenance"]["rep"] == 0
        assert record["evaluator_fold"] == {
            "rep": 0,
            "fold": 1,
            "k": K,
            "folds_sha256": ws.sha256_file(folds_path),
            "export_sha256": ec.export_sha256(exports),
            "seed": 42,
            "config_sha256": identity.config_sha256,
        }

        # The same run takes its fold of the corpus, filed beside the other folds' shares.
        final = pe.predict(task, "corpus-fold", fold=1, use_cpu=True)
        assert final.name == f"{run_id}-corpus-fold"
        assert calls["predict"]["run_id"] == run_id
        record = json.loads((final / "predict_provenance.workspace.json").read_text())
        assert record["population"] == "corpus-fold"
        assert record["evaluator_run_id"] == run_id
        assert record["input_provenance"]["fold"] == 1

    # A run of another repetition trains at THAT repetition's seed, on that repetition's
    # fold, under an id that names both: the repetition's seed reaches every place one is
    # read without being asked for.
    first = te.fold_run("generation", 0, 1, SEED)
    assert te.train("generation", fold=0, rep=1) == 0
    of_rep = te.fold_run("generation", 1, 0, SEED + 1)
    assert of_rep.config_sha256 == first.config_sha256
    assert of_rep.run_id == f"generation-rep1-fold0-s43-c{first.config_sha256[:8]}"
    handed = calls["train"]
    assert handed["run_id"] == of_rep.run_id
    assert handed["kwargs"]["random_seed"] == SEED + 1
    assert handed["kwargs"]["trainer_args"] == {
        "seed": SEED + 1,
        "data_seed": SEED + 1,
    }
    pd.testing.assert_frame_equal(
        handed["test"], pd.read_csv(te._fold_dir(1, 0) / "generation.heldout.csv")
    )
    record = json.loads(
        (
            ec.TRAIN_OUTPUTS / of_rep.run_id / "train_provenance.workspace.json"
        ).read_text()
    )
    assert (record["rep"], record["fold"], record["seed"]) == (1, 0, SEED + 1)
    assert record["rep_seed"] == SEED + 1
    assert ec.recorded_fold_run_id(record) == of_rep.run_id
    # The repetition is in the id in its own right: the same fold number at the same
    # seed is still another run.
    assert te.fold_run("generation", 1, 1, SEED).run_id != first.run_id
    # Prediction finds that run from the repetition alone - its seed is the staged
    # file's, not the pinned one - and the output is filed under the run's own id.
    final = pe.predict("generation", "fold", fold=0, rep=1, use_cpu=True)
    assert final.name == f"{of_rep.run_id}-fold"
    assert calls["predict"]["run_id"] == of_rep.run_id
    record = json.loads((final / "predict_provenance.workspace.json").read_text())
    assert record["input_provenance"]["rep"] == 1
    assert (record["evaluator_fold"]["rep"], record["evaluator_fold"]["fold"]) == (1, 0)
    assert record["evaluator_fold"]["seed"] == SEED + 1

    # A seed asked for is a second run beside the first: same configuration hash, its
    # own id, and the seed in every place one is read.
    assert te.train("generation", fold=1, seed=7) == 0
    second = te.fold_run("generation", 0, 1, 7)
    assert second.config_sha256 == first.config_sha256
    assert second.run_id == first.run_id.replace("-s42-", "-s7-")
    assert calls["train"]["run_id"] == second.run_id
    assert calls["train"]["kwargs"]["random_seed"] == 7
    assert calls["train"]["kwargs"]["trainer_args"] == {"seed": 7, "data_seed": 7}
    final = pe.predict("generation", "fold", fold=1, seed=7, use_cpu=True)
    assert final.name == f"{second.run_id}-fold"
    for single_split in (
        lambda: te.train("generation", seed=7),
        lambda: te.train("generation", rep=1),
    ):
        _refuses(single_split, "--seed and --rep belong to a fold run")
    # Anything else in the configuration is another configuration, and another id.
    changed = te._task_config("generation")
    changed["train_kwargs"]["train_epochs"] += 1
    assert te.fold_run("generation", 0, 1, SEED, config=changed).run_id != first.run_id

    # Any other fold is in-sample for that run, and there is no falling back to "latest".
    _refuses(
        lambda: pe.predict("generation", "fold", fold=2, evaluator_run_id=first.run_id),
        "has seen these items",
    )
    _refuses(lambda: pe.predict("generation", "fold", fold=2), "generation-rep0-fold2")
    _refuses(
        lambda: pe.predict(
            "generation", "corpus-fold", fold=2, evaluator_run_id=first.run_id
        ),
        "has seen these items",
    )


def check_fold_guards(exports: Path, folds_path: Path, pooled, base: Path) -> None:
    # An assignment from another export is refused, in either direction.
    _folds, sidecar = ec.load_folds(folds_path)
    other = base / "other-folds" / "folds.csv"
    other.parent.mkdir()
    on_disk = pd.read_csv(folds_path, dtype={"record_uuid": str, "query_key": str})
    on_disk.iloc[1:].to_csv(other, index=False, lineterminator="\n")
    sidecar = {**sidecar, "output_sha256": ws.sha256_file(other)}
    ec.sidecar_path(other).write_text(json.dumps(sidecar))
    _refuses(
        lambda: te.combine_fold(exports, 0, other), "1 annotated record(s) have no"
    )
    _refuses(lambda: pe.stage_annotated(exports, 0, other), "does not cover the export")
    _refuses(lambda: te.combine_fold(exports, K, folds_path), "outside this assignment")

    # A fold whose held-out part lacks a class is refused whole, before anything is written.
    scarce = {task: frame.copy() for task, frame in pooled.items()}
    positives = scarce["generation"].loc[
        scarce["generation"]["unsafe_content"], "record_uuid"
    ]
    scarce["generation"].loc[
        scarce["generation"]["record_uuid"].isin(positives.unique()[3:]),
        "unsafe_content",
    ] = False
    scarce_exports = base / "scarce-exports"
    write_export_tree(scarce, scarce_exports)
    scarce_folds = _write_assignment(base / "scarce-folds", scarce_exports)
    counts = ec.load_folds(scarce_folds)[0].merge(
        scarce["generation"]
        .groupby("record_uuid")["unsafe_content"]
        .max()
        .reset_index()
    )
    # Three positives cannot reach five folds, however they are dealt.
    empty = sorted(set(range(K)) - set(counts.loc[counts["unsafe_content"], "fold"]))
    assert len(empty) >= 2
    before = sorted(p.name for p in te._fold_dir(0, empty[0]).iterdir())
    _refuses(
        lambda: te.combine_fold(scarce_exports, empty[0], scarce_folds),
        "label_unsafe_content has 0 positive",
    )
    assert sorted(p.name for p in te._fold_dir(0, empty[0]).iterdir()) == before

    # Rebuilding the assignment makes everything staged from the old one stale.
    te._training_csv("retrieval", 0)
    _write_assignment(folds_path.parent, exports, seed=SEED + 1)
    _refuses(lambda: te._training_csv("retrieval", 0), "folds moved after staging")
    _refuses(lambda: pe.staged_csv("retrieval", "fold", 0), "folds moved after staging")
    _refuses(
        lambda: pe.staged_csv("retrieval", "corpus-fold", 0),
        "folds moved after staging",
    )


@contextlib.contextmanager
def scratch_workspace(pooled, corpus):
    """A generated workspace under data/ (gitignored): an export tree, a corpus and an
    assignment, with the scripts' path constants pointed at it. Yields (base, exports,
    folds_path); everything is removed and the constants restored afterwards.

    The export tree is put where the pinned freeze would be, inside the scratch
    workspace, so it is the canonical tree as far as the scripts can tell and everything
    staged from it carries the freeze stamp. A tree anywhere else is a development tree,
    which is what check_fold_guards.py stages to see it refused."""
    base = ws.DATA_DIR / f".check-folds-{os.getpid()}"
    exports = base / "annotation" / "exports-frozen" / ec.FREEZE_DATE
    saved = (
        ec.FROZEN_EXPORTS,
        ws.DATA_DIR,
        te.TRAINING_INPUTS,
        pe.PREDICT_INPUTS,
        ec.TRAIN_OUTPUTS,
        ec.PREDICTION_OUTPUTS,
    )
    try:
        write_export_tree(pooled, exports)
        write_corpus(base / "corpus")
        ec.FROZEN_EXPORTS = exports
        ws.DATA_DIR = base
        folds_path = _write_assignment(base / "folds", exports, corpus)
        te.TRAINING_INPUTS = base / "eval-inputs" / "training"
        pe.PREDICT_INPUTS = base / "eval-inputs" / "predict"
        ec.TRAIN_OUTPUTS = base / "eval" / "train_outputs"
        ec.PREDICTION_OUTPUTS = base / "eval" / "prediction_outputs"
        yield base, exports, folds_path
    finally:
        (
            ec.FROZEN_EXPORTS,
            ws.DATA_DIR,
            te.TRAINING_INPUTS,
            pe.PREDICT_INPUTS,
            ec.TRAIN_OUTPUTS,
            ec.PREDICTION_OUTPUTS,
        ) = saved
        shutil.rmtree(base, ignore_errors=True)


def check_fold_pipeline(pooled, corpus) -> None:
    with scratch_workspace(pooled, corpus) as (base, exports, folds_path):
        for name, check in {
            "fold staging partitions the pool": check_fold_staging,
            "every corpus record has a fold": check_corpus_folds,
            "fold runs, up to the tlmtc call": check_fold_runs,
        }.items():
            check(exports, folds_path)
            print(f"ok  {name}")
        check_fold_guards(exports, folds_path, pooled, base)
        print("ok  fold guards")
    with scratch_workspace(refused_first_draw(pooled, corpus), corpus) as scratch:
        check_redrawn_fold_run(*scratch[1:])
        print("ok  a redrawn repetition trains at its own seed")


def check_redrawn_fold_run(exports: Path, folds_path: Path) -> None:
    # Repetition 0 of this export was dealt at another seed than its own, because the
    # plain deal left the last fold without a positive of a trained label. The fold is
    # staged from the deal that was kept, so its held-out file has both classes...
    task, label = REFUSED_LABEL
    sidecar = ec.load_folds(folds_path)[1]
    assert sidecar["draws"][0]["n_rejected"] > 0
    assert sidecar["deal_seeds"][0] != SEED == ec.rep_seed(sidecar, 0)
    # A never-annotated record falls by the repetition's own seed, not by the seed of the
    # draw that was kept: a rejected draw moves no part of the unannotated corpus.
    resolve, fields = ec.corpus_fold_resolver(folds_path, 0)
    assert fields["rep_seed"] == SEED
    for i in range(N_UNANNOTATED):
        query = f"Unbefragt {i} zu alpha?"
        dealt = hashlib.sha256(f"{SEED}\t{ec.query_key(query)}".encode())
        assert resolve("unlisted", query) == (int(dealt.hexdigest(), 16) % K, "hash")
    assert te.combine_fold(exports, K - 1, folds_path) == 0
    heldout = pd.read_csv(te._fold_dir(0, K - 1) / f"{task}.heldout.csv")
    assert heldout[f"label_{label}"].nunique() == 2
    # ...and its run trains at the repetition's own seed, 42, in every place a seed is
    # read and in its id: how many draws were rejected changes the folds and not the seed.
    calls = use_stand_in_tlmtc()
    assert te.train(task, fold=K - 1) == 0
    identity = te.fold_run(task, 0, K - 1, SEED)
    assert (
        identity.run_id == f"{task}-rep0-fold{K - 1}-s42-c{identity.config_sha256[:8]}"
    )
    handed = calls["train"]
    assert handed["run_id"] == identity.run_id
    assert handed["kwargs"]["random_seed"] == SEED
    assert handed["kwargs"]["trainer_args"] == {"seed": SEED, "data_seed": SEED}
    record = json.loads(
        (
            ec.TRAIN_OUTPUTS / identity.run_id / "train_provenance.workspace.json"
        ).read_text()
    )
    assert record["seed"] == record["rep_seed"] == SEED
    assert record["folds_sha256"] == ws.sha256_file(folds_path)


def _refuses(call, fragment: str) -> None:
    try:
        call()
    except SystemExit as exc:
        assert fragment in str(exc), exc
    else:
        raise AssertionError(f"expected a refusal mentioning {fragment!r}")


def main() -> int:
    pooled, corpus = synthetic_export()
    result = built(pooled, corpus)
    checks = {
        "query key normalisation": check_query_key,
        "grouping by query, across tasks": lambda: check_grouping(
            pooled, corpus, result
        ),
        "untraced grounding records": lambda: check_untraced_records(pooled, corpus),
        "tracing a record through the corpus": check_corpus_tracing,
        "audit of queries with several records": lambda: check_audit(pooled, corpus),
        "determinism under the seed": lambda: check_determinism(pooled, corpus, result),
        "the labels place no query": lambda: check_label_independence(
            pooled, corpus, result
        ),
        "a draw that cannot be trained is redrawn, on record": lambda: check_redraw(
            pooled, corpus, result
        ),
        "classes are counted as training sees them": lambda: check_class_counts(pooled),
        "repetitions are separate partitions": lambda: check_repetitions(
            pooled, corpus, result
        ),
        "programme stratification": lambda: check_programme_stratification(result),
        "what no draw can train is refused": lambda: check_feasibility(
            pooled, corpus, result
        ),
        "build_folds.py end to end": lambda: check_cli(pooled),
    }
    for name, check in checks.items():
        check()
        print(f"ok  {name}")
    check_fold_pipeline(pooled, corpus)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
