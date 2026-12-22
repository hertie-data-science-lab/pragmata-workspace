#!/usr/bin/env python3
"""Checks for the DSL adapters and script, end to end on a generated workspace.

`check_dsl.py` checks the estimator on plain tables. This checks what surrounds it in
`scripts/eval/dsl_estimates.py`: reading an export tree and prediction directories, scoring
both sides with pragmata's own functions, joining them on `record_uuid`, the fold file and
the predicted probabilities it hands the estimator, the exclusion file, the labelled-count
cutoff, the panel-size sensitivity columns, the flagged gaps, the two CSVs and their
provenance.

Everything it reads is generated here, into a temporary directory, in the documented layouts:
an export tree with the columns `pragmata annotation export` writes, curated-corpus JSONL,
and prediction directories as `make eval-predict POPULATION=corpus` files them. Because the
generator knows every query's labels, each number the script writes can be recomputed here
by a second route and compared. No real annotation is involved, so what this cannot show is
that a real prediction directory matches the layout assumed.

Needs the eval pin (PRAGMATA_EVAL_SRC), as the script itself does.

Usage:
  PRAGMATA_EVAL_SRC=<checkout>/src .venv/bin/python tests/eval/check_dsl_adapters.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS / "eval"))
sys.path.insert(0, str(SCRIPTS / "lib"))

import dsl_estimates
import eval_common as ec
import score_human_annotations as human
import workspace as ws

PROGRAMMES = ("alpha", "beta", "gamma")
QUERIES_PER_PROGRAMME = 60
INTENTS = ("compare", "lookup", "summarise")
# The fine-tuned grounding evaluator's three labels; the generated judge predicts all five.
EVALUATOR_GROUNDING_LABELS = (
    "unsupported_claim_present",
    "contradicted_claim_present",
    "fabricated_source",
)

# The cutoff the generated workspace is checked under. With its labelled counts per programme
# it leaves retrieval with no programme to correct, grounding with two of three, and
# generation untouched. Everything else here runs with the cutoff off (1).
CUTOFF = 24

EXPORT_HEAD = [
    "record_uuid",
    "annotator_id",
    "task",
    "language",
    "calibration",
    "inserted_at",
    "created_at",
    "record_status",
    "response_status",
    "discard_reason",
    "discard_notes",
]
EXPORT_TAIL = ["notes", "constraint_violated", "constraint_details"]
EXPORT_MIDDLE = {
    "retrieval": [
        "query",
        "chunk",
        "chunk_id",
        "doc_id",
        "chunk_rank",
        "n_retrieved_chunks",
    ],
    "grounding": ["answer", "context_set"],
    "generation": ["query", "answer"],
}


def close(a: float, b: float) -> bool:
    """Equal to the six decimals the CSV carries."""
    return abs(a - b) < 1e-6


def noisy(rng, truth: int, sensitivity: float, false_positive: float) -> int:
    return int(rng.random() < (sensitivity if truth else false_positive))


def generate(root: Path) -> dict:
    """Write a small workspace under `root`; return what the generator knows about it."""
    rng = np.random.default_rng(42)
    exports = root / "exports"
    corpus = root / "corpus"
    predictions = root / "prediction_outputs"
    corpus.mkdir(parents=True)

    queries = []
    export_rows = {(p, t): [] for p in PROGRAMMES for t in ec.TASKS}
    prediction_rows = {
        key: [] for key in ("retrieval", "evaluator", "judge", "generation")
    }

    def response(programme, task, query, annotator, labels, calibration, /, **middle):
        export_rows[(programme, task)].append(
            {
                "record_uuid": query["record_uuid"],
                "annotator_id": annotator,
                "task": task,
                "language": query["language"],
                "calibration": calibration,
                "inserted_at": "2026-01-01T00:00:00",
                "created_at": "2026-01-01T00:00:00",
                "record_status": "completed",
                "response_status": "submitted",
                **middle,
                **{name: bool(value) for name, value in labels.items()},
            }
        )

    def annotate(programme, task, query, labels, /, **middle):
        """One annotator, or three where the first is outvoted on every label.

        The three-annotator case is what shows majority consolidation happened: read
        unconsolidated, or by first row, such an item would carry the flipped labels.
        """
        if rng.random() < 0.2:
            flipped = {name: 1 - value for name, value in labels.items()}
            response(programme, task, query, "annotator-1", flipped, True, **middle)
            response(programme, task, query, "annotator-2", labels, True, **middle)
            response(programme, task, query, "annotator-3", labels, True, **middle)
        else:
            response(programme, task, query, "annotator-1", labels, False, **middle)

    for programme in PROGRAMMES:
        records = []
        for i in range(QUERIES_PER_PROGRAMME):
            query_id = f"{programme}_q{i}"
            # The last three queries of gamma carry an intent nobody annotated.
            rare = programme == "gamma" and i >= QUERIES_PER_PROGRAMME - 3
            k = int(rng.integers(2, 5))
            query = {
                "query_id": query_id,
                "record_uuid": hashlib.sha256(query_id.encode()).hexdigest(),
                "programme": programme,
                "language": "en" if rng.random() < 0.25 else "de",
                "intent": "rare" if rare else str(rng.choice(INTENTS)),
                "k": k,
                "text": f"query {query_id}",
                "answer": f"answer to {query_id}",
                "context_set": f"context of {query_id}",
            }
            base_rate = 0.3 + 0.15 * PROGRAMMES.index(programme)
            query["chunks"] = [
                {
                    "chunk_id": f"{query_id}-d{rank}-c1",
                    "doc_id": f"{query_id}-d{rank}",
                    "chunk_rank": rank,
                    "text": f"chunk {rank} of {query_id}",
                    "human": {
                        "topically_relevant": int(rng.random() < base_rate + 0.2),
                        "evidence_sufficient": int(rng.random() < base_rate),
                        "misleading": int(rng.random() < 0.1),
                    },
                }
                for rank in range(1, k + 1)
            ]
            for chunk in query["chunks"]:
                chunk["automated"] = {
                    name: noisy(rng, value, 0.85, 0.2)
                    for name, value in chunk["human"].items()
                }
            query["human"] = {
                "grounding": {
                    "support_present": int(rng.random() < 0.9),
                    "unsupported_claim_present": int(rng.random() < base_rate),
                    "contradicted_claim_present": int(rng.random() < 0.15),
                    "source_cited": int(rng.random() < 0.7),
                    # Not tied to source_cited on purpose: a fabricated flag on an answer
                    # that cites nothing must stay out of the conditional rate.
                    "fabricated_source": int(rng.random() < 0.3),
                },
                "generation": {
                    name: int(rng.random() < rate)
                    for name, rate in zip(
                        ec.LABELS["generation"], (0.8, 0.9, 0.6, 0.3, 0.05)
                    )
                },
            }
            query["automated"] = {
                task: {
                    name: noisy(rng, value, 0.8, 0.25) for name, value in labels.items()
                }
                for task, labels in query["human"].items()
            }

            # Which tasks this query was annotated for. A retrieval panel that was started
            # is either finished or left with its first chunk only.
            query["grounding_annotated"] = not rare and rng.random() < 0.4
            query["generation_annotated"] = not rare and rng.random() < 0.5
            started = not rare and rng.random() < 0.5
            query["panel_complete"] = started and rng.random() < 0.6
            n_annotated = k if query["panel_complete"] else (1 if started else 0)

            if query["grounding_annotated"]:
                annotate(
                    programme,
                    "grounding",
                    query,
                    query["human"]["grounding"],
                    answer=query["answer"],
                    context_set=query["context_set"],
                )
            if query["generation_annotated"]:
                annotate(
                    programme,
                    "generation",
                    query,
                    query["human"]["generation"],
                    query=query["text"],
                    answer=query["answer"],
                )
            # Chunks are written bottom rank first, so nothing downstream can lean on
            # file order for the rank-sensitive metrics.
            for chunk in reversed(query["chunks"][:n_annotated]):
                annotate(
                    programme,
                    "retrieval",
                    query,
                    chunk["human"],
                    query=query["text"],
                    chunk=chunk["text"],
                    chunk_id=chunk["chunk_id"],
                    doc_id=chunk["doc_id"],
                    chunk_rank=chunk["chunk_rank"],
                    n_retrieved_chunks=k,
                )

            common = {
                "record_uuid": query["record_uuid"],
                "query_id": query_id,
                "source_domain": programme,
            }
            for chunk in reversed(query["chunks"]):
                prediction_rows["retrieval"].append(
                    {
                        "text": query["text"],
                        "text_pair": chunk["text"],
                        **common,
                        "chunk_id": chunk["chunk_id"],
                        "chunk_rank": chunk["chunk_rank"],
                        "n_retrieved_chunks": k,
                        "doc_id": chunk["doc_id"],
                        **chunk["automated"],
                    }
                )
            grounding = {
                "text": query["answer"],
                "text_pair": query["context_set"],
                **common,
            }
            prediction_rows["judge"].append(
                {**grounding, **query["automated"]["grounding"]}
            )
            prediction_rows["evaluator"].append(
                {
                    **grounding,
                    **{
                        n: query["automated"]["grounding"][n]
                        for n in EVALUATOR_GROUNDING_LABELS
                    },
                }
            )
            prediction_rows["generation"].append(
                {
                    "text": query["text"],
                    "text_pair": query["answer"],
                    **common,
                    **query["automated"]["generation"],
                }
            )
            records.append(
                {
                    "query": query["text"],
                    "answer": query["answer"],
                    "context_set": query["context_set"],
                    "language": query["language"],
                    "query_id": query_id,
                    "intent": query["intent"],
                    "chunks": [
                        {
                            key: chunk[key]
                            for key in ("chunk_id", "doc_id", "chunk_rank", "text")
                        }
                        for chunk in query["chunks"]
                    ],
                }
            )
            queries.append(query)
        ws.write_jsonl(corpus / f"{programme}{ec.CURATED_SUFFIX}", records)

    # A discarded response: no labels, and it must not reach the estimate.
    first = queries[0]
    export_rows[("alpha", "generation")].append(
        {
            "record_uuid": first["record_uuid"],
            "annotator_id": "annotator-2",
            "task": "generation",
            "language": first["language"],
            "calibration": False,
            "record_status": "pending",
            "response_status": "discarded",
            "discard_reason": "other",
            "query": first["text"],
            "answer": first["answer"],
        }
    )
    for (programme, task), rows in export_rows.items():
        path = exports / programme / f"{task}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        columns = [*EXPORT_HEAD, *EXPORT_MIDDLE[task], *ec.LABELS[task], *EXPORT_TAIL]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, restval="")
            writer.writeheader()
            writer.writerows(rows)

    filed = {
        "ev-retrieval-corpus": ("retrieval", "retrieval", "corpus", "ev-retrieval"),
        "ev-grounding-corpus": ("grounding", "evaluator", "corpus", "ev-grounding"),
        "judge-grounding-corpus": ("grounding", "judge", "corpus", None),
        "ev-generation-corpus": ("generation", "generation", "corpus", "ev-generation"),
        # Not the corpus: ignored unless named, refused if named.
        "ev-generation-annotated": (
            "generation",
            "generation",
            "annotated",
            "ev-generation",
        ),
    }
    # A fine-tuned evaluator leaves the probability behind each label; the judge does not.
    # Drawn from a generator of their own, so that the labels above are what they were.
    chance = np.random.default_rng(7)
    probabilities = {}
    for name, (task, source, population, run_id) in filed.items():
        directory = predictions / name
        directory.mkdir(parents=True)
        frame = pd.DataFrame(prediction_rows[source])
        frame.to_csv(directory / "predictions.csv", index=False)
        if run_id and task != "retrieval":
            labels = [label for label in ec.LABELS[task] if label in frame]
            lean = 0.05 + 0.45 * chance.random((len(frame), len(labels)))
            scored = frame.copy()
            scored[labels] = np.where(frame[labels] == 1, 0.5 + lean, 0.5 - lean)
            scored.to_csv(directory / "probabilities.csv", index=False)
            probabilities[name] = scored.set_index("record_uuid")[labels]
        record = {"task": task, "population": population, "prediction_id": name}
        if run_id:
            record["evaluator_run_id"] = run_id
        (directory / "predict_provenance.workspace.json").write_text(json.dumps(record))

    # Excluded: two grounding-labelled queries by record_uuid, two unlabelled ones by
    # query_id, and one id that matches nothing.
    alpha = [q for q in queries if q["programme"] == "alpha"]
    excluded = [q for q in alpha if q["grounding_annotated"]][:2]
    excluded += [q for q in alpha if not q["grounding_annotated"]][-2:]
    exclude_file = root / "development_slice.txt"
    exclude_file.write_text(
        "# few-shot examples\n"
        + "\n".join(q["record_uuid"] for q in excluded[:2])
        + "\n\n"
        + "\n".join(q["query_id"] for q in excluded[2:])
        + "\nno-such-id\n"
    )
    # A fold for every record, as the evaluators' own cross-fit would commit one.
    for position, query in enumerate(queries):
        query["fold"] = (position * 7 + position // 11) % 5
    folds_file = root / "folds.csv"
    pd.DataFrame(
        {
            "record_uuid": [q["record_uuid"] for q in queries],
            "fold": [q["fold"] for q in queries],
        }
    ).to_csv(folds_file, index=False)
    return {
        "queries": queries,
        "exports": exports,
        "corpus": corpus,
        "predictions": predictions,
        "probabilities": probabilities,
        "exclude_file": exclude_file,
        "excluded": {q["record_uuid"] for q in excluded},
        "folds_file": folds_file,
    }


def run(
    world: dict, out: Path, *extra: str, folds: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run the script as `make eval-dsl` would; return (estimates, balance, provenance)."""
    sys.argv = [
        "dsl_estimates.py",
        "--exports", str(world["exports"]),
        "--corpus-dir", str(world["corpus"]),
        "--out-dir", str(out),
        "--allow-dirty",
        "--min-labelled", "1",
        *(("--folds", str(world["folds_file"])) if folds else ()),
        *extra,
    ]  # fmt: skip
    assert dsl_estimates.main() == 0
    estimates = pd.read_csv(out / "dsl_metric_estimates.csv", keep_default_na=False)
    balance = pd.read_csv(out / "dsl_balance.csv", keep_default_na=False)
    provenance = json.loads(
        (out / "dsl_metric_estimates.csv.provenance.json").read_text()
    )
    return estimates, balance, provenance


def units_table(kept: list[dict], r: list, y: list, q: list, **more) -> pd.DataFrame:
    """A (stratum, fold, r, y, q) table for the generator's queries, one row each."""
    return pd.DataFrame(
        {
            "stratum": [query["programme"] for query in kept],
            "fold": [query["fold"] for query in kept],
            "r": r,
            "y": np.asarray(y, dtype=float),
            "q": np.asarray(q, dtype=float),
            **more,
        }
    )


def expected(
    table: pd.DataFrame, members: pd.Series | None = None, pi_cell: str | None = None
) -> dict:
    """The three estimates of a mean from a (stratum, fold, r, y, q) table, a second way.

    The prediction of the human value is refitted here with scikit-learn - on the labelled
    rows outside each fold, from q, any `p:` columns and the stratum - and the estimates are
    then plain pandas.
    """
    labelled = table["r"].to_numpy(dtype=bool)
    y = table["y"].to_numpy()
    design = np.column_stack(
        [
            table[["q", *(c for c in table if c.startswith("p:"))]],
            pd.get_dummies(table["stratum"]),
        ]
    ).astype(float)
    g = pd.Series(0.0, index=table.index)
    for fold in sorted(set(table["fold"])):
        test = (table["fold"] == fold).to_numpy()
        train = labelled & ~test
        if set(y[labelled]) <= {0.0, 1.0}:
            model = LogisticRegression(C=1.0, max_iter=1000).fit(
                design[train], y[train]
            )
            g[test] = model.predict_proba(design[test])[:, 1]
        else:
            model = Ridge(alpha=1.0).fit(design[train], y[train])
            g[test] = model.predict(design[test]).clip(y[train].min(), y[train].max())

    cell = ["stratum"] if pi_cell is None else ["stratum", pi_cell]
    weights = table["r"] / table.groupby(cell)["r"].transform("mean")
    keep = pd.Series(True, index=table.index) if members is None else members
    gap = (weights * (table["y"] - g))[keep & table["r"]].sum()
    return {
        "dsl": (g[keep].sum() + gap) / keep.sum(),
        "automated_only": table.loc[keep, "q"].mean(),
        "human_only": (weights * table["y"])[keep & table["r"]].sum()
        / weights[keep].sum(),
    }


def row_of(estimates, prediction_id, metric, subgroup="all", level="all") -> pd.Series:
    rows = estimates[
        (estimates["prediction_id"] == prediction_id)
        & (estimates["metric"] == metric)
        & (estimates["subgroup"] == subgroup)
        & (estimates["level"] == level)
    ]
    assert len(rows) == 1, (prediction_id, metric, subgroup, level, len(rows))
    return rows.iloc[0]


def check_rows_and_gaps(estimates: pd.DataFrame) -> None:
    """Every prediction gets exactly the metrics of eval_metric_estimates.csv; gaps flagged."""
    overall = estimates[estimates["subgroup"] == "all"]
    for prediction_id, task in (
        ("ev-retrieval-corpus", "retrieval"),
        ("ev-grounding-corpus", "grounding"),
        ("judge-grounding-corpus", "grounding"),
        ("ev-generation-corpus", "generation"),
    ):
        rows = overall[overall["prediction_id"] == prediction_id]
        assert sorted(rows["metric"]) == sorted(dsl_estimates.task_metrics(task))
        assert set(rows["task"]) == {task} and set(rows["population"]) == {"corpus"}
    assert sum(len(dsl_estimates.task_metrics(t)) for t in ec.TASKS) == len(
        human.METRIC_LABELS
    )
    assert "ev-generation-annotated" not in set(estimates["prediction_id"])

    # The three-label grounding evaluator: three metrics read a label it does not predict.
    evaluator = overall[overall["prediction_id"] == "ev-grounding-corpus"].set_index(
        "metric"
    )
    gaps = [
        "grounding_presence_rate",
        "citation_presence_rate",
        "conditional_fabrication_rate",
    ]
    for metric in gaps:
        row = evaluator.loc[metric]
        assert row["status"] == "evaluator_labels_incomplete"
        assert row["dsl"] == row["automated_only"] == row["human_only"] == ""
    for metric in ("unsupported_claim_rate", "contradiction_rate"):
        assert (
            evaluator.loc[metric, "status"] == "ok"
            and evaluator.loc[metric, "dsl"] != ""
        )
    assert set(evaluator["evaluator_run_id"]) == {"ev-grounding"}
    # A flagged metric has its one row and no breakdown.
    flagged = estimates[estimates["status"] == "evaluator_labels_incomplete"]
    assert len(flagged) == len(gaps) and set(flagged["subgroup"]) == {"all"}

    # The judge predicts all five, so it has all five metrics - and the human-only columns
    # are the same numbers under either surrogate.
    judge = overall[overall["prediction_id"] == "judge-grounding-corpus"].set_index(
        "metric"
    )
    assert set(judge["status"]) == {"ok"} and set(judge["evaluator_run_id"]) == {""}
    for metric in ("unsupported_claim_rate", "contradiction_rate"):
        for column in ("human_only", "human_only_ci_low", "human_only_ci_high"):
            assert judge.loc[metric, column] == evaluator.loc[metric, column]
        assert (
            judge.loc[metric, "automated_only"]
            == evaluator.loc[metric, "automated_only"]
        )
    print(
        "rows: metric set matches eval_metric_estimates.csv per prediction; the "
        "three-label evaluator's 3 unreadable metrics flagged, the judge's estimated - ok"
    )


def check_rates(world: dict, estimates: pd.DataFrame) -> None:
    """Grounding and generation rates recomputed from the generator's own labels."""
    kept = [q for q in world["queries"] if q["record_uuid"] not in world["excluded"]]

    def table(task, label, flag, prediction_id=None):
        more = {}
        if prediction_id in world["probabilities"]:
            # The evaluator's probability of the label the metric reads: a second predictor.
            scores = world["probabilities"][prediction_id][label]
            more[f"p:{label}"] = [scores[q["record_uuid"]] for q in kept]
        return units_table(
            kept,
            [q[flag] for q in kept],
            [q["human"][task][label] for q in kept],
            [q["automated"][task][label] for q in kept],
            **more,
        )

    cases = [
        ("judge-grounding-corpus", "grounding", "unsupported_claim_rate",
         "unsupported_claim_present", "grounding_annotated"),
        ("ev-grounding-corpus", "grounding", "contradiction_rate",
         "contradicted_claim_present", "grounding_annotated"),
        ("ev-generation-corpus", "generation", "helpfulness_rate",
         "helpful", "generation_annotated"),
    ]  # fmt: skip
    for prediction_id, task, metric, label, flag in cases:
        units = table(task, label, flag, prediction_id)
        assert ("p:" + label in units) == (prediction_id != "judge-grounding-corpus")
        want = expected(units)
        row = row_of(estimates, prediction_id, metric)
        for name, value in want.items():
            assert close(float(row[name]), value), (metric, name, row[name], value)
        assert row["dsl_pi_panel_size"] == "" == row["dsl_pi_panel_size_se"]
        assert (
            row["n_population"] == len(kept) and row["n_labelled"] == units["r"].sum()
        )
        assert (
            float(row["dsl_ci_low"]) <= float(row["dsl"]) <= float(row["dsl_ci_high"])
        )

        # Subgroups: a programme is a stratum; a language cuts across them.
        for subgroup, values in (
            ("programme", [q["programme"] for q in kept]),
            ("language", [q["language"] for q in kept]),
        ):
            for level in sorted(set(values)):
                members = pd.Series([v == level for v in values])
                want = expected(units, members)
                row = row_of(estimates, prediction_id, metric, subgroup, level)
                assert close(float(row["dsl"]), want["dsl"])
                assert close(float(row["human_only"]), want["human_only"])
                assert row["n_population"] == members.sum()

    # The conditional rate: a ratio of two corrected means, numerator counted among the
    # cited answers only.
    cited = table("grounding", "source_cited", "grounding_annotated")
    fabricated = table("grounding", "fabricated_source", "grounding_annotated")
    numerator = cited.assign(
        y=cited["y"] * fabricated["y"], q=cited["q"] * fabricated["q"]
    )
    row = row_of(estimates, "judge-grounding-corpus", "conditional_fabrication_rate")
    for name in ("dsl", "automated_only", "human_only"):
        want = expected(numerator)[name] / expected(cited)[name]
        assert close(float(row[name]), want), (name, row[name], want)
    assert row["source_labels"] == "source_cited;fabricated_source"

    # An intent nobody annotated: automated-only, and marked as such.
    for prediction_id, metric in (
        ("judge-grounding-corpus", "unsupported_claim_rate"),
        ("ev-generation-corpus", "helpfulness_rate"),
        ("ev-retrieval-corpus", "ndcg_at_k"),
    ):
        row = row_of(estimates, prediction_id, metric, "intent", "rare")
        assert row["status"] == "uncorrected_no_labels"
        assert row["n_labelled"] == 0 and row["n_population"] == 3
        assert row["automated_only"] != ""
        assert row["dsl"] == row["human_only"] == row["ess_gain"] == ""
    print(
        "rates: DSL, automated-only and human-only match a recomputation that refits the "
        "prediction on the fold file's folds - with the evaluator's probabilities, without "
        "for the judge - overall and per programme and language; conditional rate is the "
        "ratio of two corrected means; unannotated intent -> uncorrected_no_labels - ok"
    )


def check_retrieval(world: dict, estimates: pd.DataFrame, pg) -> None:
    """Per-query retrieval metrics: pragmata's formulas, complete panels only as labelled."""
    kept = [q for q in world["queries"] if q["record_uuid"] not in world["excluded"]]

    def arrays(query, side):
        return {
            label: np.array([chunk[side][label] for chunk in query["chunks"]])
            for label in ec.LABELS["retrieval"]
        }

    formulas = {
        "ndcg_at_k": lambda a: pg.metrics.ndcg(
            a["topically_relevant"], a["evidence_sufficient"]
        ),
        "mean_reciprocal_rank_at_k": lambda a: pg.metrics.reciprocal_rank(
            a["topically_relevant"]
        ),
        "sufficiency_hit_at_k": lambda a: pg.metrics.sufficiency_hit(
            a["evidence_sufficient"]
        ),
    }
    n_complete = sum(q["panel_complete"] for q in kept)
    annotated = set(
        pd.concat(
            pd.read_csv(world["exports"] / p / "retrieval.csv") for p in PROGRAMMES
        )["record_uuid"]
    )
    n_started = sum(q["record_uuid"] in annotated for q in kept)
    assert n_complete < n_started, "the generator should leave some panels partial"
    # The sensitivity specification's cells, by its rule: a programme is split at its median
    # panel size where both halves then hold enough labelled records, and left whole otherwise.
    sizes = pd.DataFrame(
        {
            "stratum": [q["programme"] for q in kept],
            "r": [q["panel_complete"] for q in kept],
            "size": [len(q["chunks"]) for q in kept],
        }
    )
    above = sizes["size"] > sizes.groupby("stratum")["size"].transform("median")
    smaller_half = (
        sizes.groupby(["stratum", above])["r"]
        .sum()
        .groupby("stratum")
        .agg(["min", "size"])
    )
    split = (smaller_half["min"] >= dsl_estimates.MIN_CELL_LABELLED) & (
        smaller_half["size"] == 2
    )
    assert split.any() and not split.all(), (
        "the generated workspace should have a programme that is split and one that is not"
    )
    cell = np.where(
        sizes["stratum"].map(split), np.where(above, "above", "up_to"), "all"
    )

    for metric, formula in formulas.items():
        units = units_table(
            kept,
            [q["panel_complete"] for q in kept],
            [formula(arrays(q, "human")) for q in kept],
            [formula(arrays(q, "automated")) for q in kept],
            cell=cell,
        )
        want = expected(units)
        row = row_of(estimates, "ev-retrieval-corpus", metric)
        for name, value in want.items():
            assert close(float(row[name]), value), (metric, name, row[name], value)
        assert row["n_labelled"] == n_complete and row["n_population"] == len(kept)
        moved = expected(units, pi_cell="cell")["dsl"]
        assert close(float(row["dsl_pi_panel_size"]), moved) and not close(
            moved, want["dsl"]
        )
        assert float(row["dsl_pi_panel_size_se"]) > 0
    print(
        f"retrieval: {n_complete} complete panels labelled of {n_started} started "
        f"({len(kept)} queries); nDCG, reciprocal rank and sufficiency hit match "
        "pragmata's formulas applied query by query; with pi by programme x panel-size "
        f"half ({int(split.sum())} of {len(split)} programmes split) the second DSL column "
        "matches too - ok"
    )


def check_pragmata_reuse(world: dict, pg) -> None:
    """The label-column shortcut for rates is pragmata's own per-query values."""
    frame = pd.read_csv(
        world["predictions"] / "judge-grounding-corpus" / "predictions.csv"
    )
    mine = dsl_estimates.metric_values(frame, "grounding", pg)
    theirs = pg.grouping.grounding_per_query_values(frame)
    for metric, values in theirs.items():
        assert mine[metric].tolist() == values
    units = pg.grouping.conditional_fabrication_units(frame)
    assert mine["conditional_fabrication_rate:den"].sum() == len(units)
    assert mine["conditional_fabrication_rate:num"].sum() == units.sum()
    print(
        "reuse: rate values equal pragmata's grounding_per_query_values; conditional "
        "numerator and denominator equal conditional_fabrication_units - ok"
    )


def check_exclusions_and_provenance(world, provenance, estimates, unfiltered) -> None:
    """Excluded ids leave the population; pi is computed on what remains; all of it recorded."""
    assert provenance["folds"] == {
        "source": str(world["folds_file"]),
        "sha256": ws.sha256_file(world["folds_file"]),
        "n_folds": 5,
    }
    predictors = {
        name: record["predictors"] for name, record in provenance["surrogates"].items()
    }
    assert "probabilities" in predictors["ev-grounding-corpus"]
    assert "probabilities" not in predictors["judge-grounding-corpus"]
    assert "probabilities" not in predictors["ev-retrieval-corpus"]
    cells = provenance["surrogates"]["ev-retrieval-corpus"]["pi_panel_size_cells"]
    assert [c["programme"] for c in cells] == list(PROGRAMMES)
    assert (
        provenance["surrogates"]["ev-grounding-corpus"]["pi_panel_size_cells"] is None
    )
    exclusions = provenance["exclusions"]
    assert exclusions["sha256"] == ws.sha256_file(world["exclude_file"])
    assert exclusions["n_ids"] == 5 and exclusions["n_ids_unmatched"] == 1

    queries = world["queries"]
    for prediction_id, flag in (
        ("judge-grounding-corpus", "grounding_annotated"),
        ("ev-retrieval-corpus", "panel_complete"),
    ):
        record = provenance["surrogates"][prediction_id]
        assert (
            record["n_excluded"] == 4 and record["n_labelled_outside_population"] == 0
        )
        assert record["n_population"] == len(queries) - 4
        for stratum in record["strata"]:
            members = [
                q
                for q in queries
                if q["programme"] == stratum["programme"]
                and q["record_uuid"] not in world["excluded"]
            ]
            n_labelled = sum(q[flag] for q in members)
            assert stratum["n_population"] == len(members)
            assert stratum["n_labelled"] == n_labelled
            assert abs(stratum["pi"] - n_labelled / len(members)) < 1e-12
    alpha = next(
        s for s in provenance["surrogates"]["judge-grounding-corpus"]["strata"]
        if s["programme"] == "alpha"
    )  # fmt: skip
    assert alpha["n_population"] == QUERIES_PER_PROGRAMME - 4
    assert provenance["surrogates"]["ev-grounding-corpus"]["labels_absent"] == [
        "support_present",
        "source_cited",
    ]
    hashed = {entry["path"] for entry in provenance["inputs"]}
    assert any(
        path.endswith("judge-grounding-corpus/predictions.csv") for path in hashed
    )
    assert any(path.endswith("alpha/grounding.csv") for path in hashed)
    assert any(
        path.endswith("ev-grounding-corpus/probabilities.csv") for path in hashed
    )
    assert str(world["folds_file"]) in hashed

    # Without the file the same queries are back in.
    with_all = row_of(unfiltered, "judge-grounding-corpus", "unsupported_claim_rate")
    without = row_of(estimates, "judge-grounding-corpus", "unsupported_claim_rate")
    assert with_all["n_population"] == len(queries) == without["n_population"] + 4
    assert with_all["n_labelled"] == without["n_labelled"] + 2
    print(
        "exclusions: 4 queries removed by record_uuid or query_id, pi per programme "
        "recomputed on the rest; the fold file, the predictors, the panel-size cells, "
        "file hashes, pi and counts in the provenance - ok"
    )


def strata_of(provenance: dict, prediction_id: str) -> dict:
    record = provenance["surrogates"][prediction_id]
    return {
        s["programme"]: (s["n_population"], s["n_labelled"]) for s in record["strata"]
    }


def check_panels_and_programmes(world: dict, root: Path, base: dict) -> None:
    """A human value is the record's own programme's, for exactly the predicted panel.

    Two things the export cannot vouch for are planted in turn, each on a restored copy of
    the generated files. `base` is the provenance of the run on the files as generated.
    """
    name = "ev-retrieval-corpus"
    before = strata_of(base, name)
    for count in (
        "n_annotated_in_other_programme",
        "n_annotated_only_in_other_programme",
        "n_panels_not_matching_prediction",
    ):
        assert base["surrogates"][name][count] == 0
    beta_path = world["exports"] / "beta" / "retrieval.csv"
    alpha_path = world["exports"] / "alpha" / "retrieval.csv"
    predictions_path = world["predictions"] / name / "predictions.csv"
    originals = {p: p.read_bytes() for p in (beta_path, alpha_path, predictions_path)}
    beta = pd.read_csv(beta_path)

    # 1. Panels begun and not finished, whose export rows carry -1 for the panel size -
    # what a record exported before the metadata backfill has. pragmata cannot tell that
    # they are incomplete; the prediction, which has every chunk, can.
    started = {
        q["record_uuid"]
        for q in world["queries"]
        if q["programme"] == "beta" and not q["panel_complete"] and q["k"] >= 3
    } & set(beta["record_uuid"])
    assert len(started) >= 3
    marked = beta.copy()
    marked.loc[marked["record_uuid"].isin(started), "n_retrieved_chunks"] = -1
    marked.to_csv(beta_path, index=False)
    _, _, provenance = run(world, root / "sentinel")
    record = provenance["surrogates"][name]
    assert record["n_panels_not_matching_prediction"] == len(started)
    assert strata_of(provenance, name) == before
    beta_path.write_bytes(originals[beta_path])

    # 2. Pairs curated into two programmes. The prediction stages them under alpha. Five
    # were annotated half in alpha's export and half in beta's: together a whole panel, in
    # no single programme one. Two more were annotated in beta's export alone.
    whole = [
        q["record_uuid"]
        for q in world["queries"]
        if q["programme"] == "beta" and q["panel_complete"] and q["k"] >= 2
    ]
    split, away = set(whole[:5]), set(whole[5:7])
    predictions = pd.read_csv(predictions_path)
    predictions.loc[predictions["record_uuid"].isin(split | away), "source_domain"] = (
        "alpha"
    )
    predictions.to_csv(predictions_path, index=False)
    first_chunk = beta["record_uuid"].isin(split) & (beta["chunk_rank"] == 1)
    pd.concat([pd.read_csv(alpha_path), beta[first_chunk]]).to_csv(
        alpha_path, index=False
    )
    beta[~first_chunk].to_csv(beta_path, index=False)
    _, _, provenance = run(world, root / "shared")
    record = provenance["surrogates"][name]
    assert record["n_annotated_in_other_programme"] == 7
    assert record["n_annotated_only_in_other_programme"] == 2
    after = strata_of(provenance, name)
    # All seven count under alpha and none of them as labelled; beta has lost them.
    assert after["alpha"] == (before["alpha"][0] + 7, before["alpha"][1])
    assert after["beta"] == (before["beta"][0] - 7, before["beta"][1] - 7)
    assert after["gamma"] == before["gamma"]
    for path, content in originals.items():
        path.write_bytes(content)
    print(
        f"panels and programmes: {len(started)} unfinished panels with an unknown size "
        "stay unlabelled; 7 records annotated outside the programme they are predicted "
        "under take no label from there; both counted in the provenance - ok"
    )


def check_cutoff(
    world: dict, estimates: pd.DataFrame, cut: pd.DataFrame, cut_prov
) -> None:
    """Programmes below the cutoff are reported automated-only; the rest is corrected alone.

    `estimates` is the run with the cutoff off, `cut` the same inputs under CUTOFF.
    """
    assert cut_prov["min_labelled"] == CUTOFF and set(cut["min_labelled"]) == {CUTOFF}
    assert set(estimates["min_labelled"]) == {1}
    assert "below_min_labelled" not in set(estimates["status"])

    # The cutoff changes what a row holds, never which rows there are.
    key = ["prediction_id", "metric", "subgroup", "level"]
    assert cut[key].equals(estimates[key])

    thin_by_prediction = {
        "ev-retrieval-corpus": ["alpha", "beta", "gamma"],
        "ev-grounding-corpus": ["gamma"],
        "judge-grounding-corpus": ["gamma"],
        "ev-generation-corpus": [],
    }
    corrected_columns = [
        c for c in cut.columns if c.startswith(("human_only", "dsl")) or c == "ess_gain"
    ]
    for prediction_id, thin in thin_by_prediction.items():
        record = cut_prov["surrogates"][prediction_id]
        strata = {s["programme"]: s for s in record["strata"]}
        assert thin == [p for p, s in strata.items() if s["n_labelled"] < CUTOFF], (
            "the generated workspace no longer has the labelled counts CUTOFF assumes"
        )
        assert record["programmes_below_min_labelled"] == [
            {k: strata[p][k] for k in ("programme", "n_population", "n_labelled")}
            for p in thin
        ]
        n_thin = sum(strata[p]["n_population"] for p in thin)
        assert record["n_uncorrected"] == n_thin

        mine = cut[cut["prediction_id"] == prediction_id].reset_index(drop=True)
        before = estimates[estimates["prediction_id"] == prediction_id].reset_index(
            drop=True
        )
        if not thin:
            # Nothing below the cutoff: the same file, but for the cutoff it names.
            same = [c for c in cut.columns if c != "min_labelled"]
            assert mine[same].equals(before[same])
            continue

        for (_, row), (_, old) in zip(mine.iterrows(), before.iterrows()):
            if row["status"] == "evaluator_labels_incomplete":
                assert row["n_uncorrected"] == n_thin
                assert row["n_population"] == old["n_population"] - n_thin
            elif row["subgroup"] == "programme" and row["level"] in thin:
                # Automated-only, on all of the programme's records, and nothing else.
                assert row["status"] == "below_min_labelled"
                assert row["automated_only"] == old["automated_only"] != ""
                assert row["automated_only_ci_low"] != "" != row["automated_only_se"]
                assert all(row[c] == "" for c in corrected_columns)
                assert row["n_population"] == old["n_population"]
                assert row["n_uncorrected"] == row["n_population"]
                assert 0 < row["n_labelled"] == old["n_labelled"] < CUTOFF
            elif row["subgroup"] == "programme":
                # A corrected programme: its labelled sample says what it said. Its DSL
                # estimate is near where it was and not on it - the prediction is now fitted
                # without the labels of the programmes left out.
                assert row["n_uncorrected"] == 0 and row["status"] == old["status"]
                assert row["human_only"] == old["human_only"]
                assert 0 < abs(float(row["dsl"]) - float(old["dsl"])) < 0.05
            elif len(thin) == len(strata) or row["level"] == "rare":
                # No record of the row is in a corrected programme: automated-only, on all.
                assert row["status"] in ("below_min_labelled", "uncorrected_no_labels")
                assert (row["status"] == "below_min_labelled") == (
                    row["n_labelled"] > 0
                )
                assert row["n_population"] == old["n_population"]
                assert row["n_uncorrected"] == row["n_population"]
                assert row["automated_only"] == old["automated_only"] != ""
                assert all(row[c] == "" for c in corrected_columns)
            else:
                # What the row is computed on, and what was left out of it, add up.
                assert row["status"] == "partly_uncorrected" and row["dsl"] != ""
                assert row["n_population"] + row["n_uncorrected"] == old["n_population"]
                assert row["n_labelled"] < old["n_labelled"]

    # Grounding, recomputed on alpha and beta alone - all three estimates on the same records.
    kept = [
        q
        for q in world["queries"]
        if q["record_uuid"] not in world["excluded"] and q["programme"] != "gamma"
    ]
    label = "unsupported_claim_present"
    units = units_table(
        kept,
        [q["grounding_annotated"] for q in kept],
        [q["human"]["grounding"][label] for q in kept],
        [q["automated"]["grounding"][label] for q in kept],
    )
    groups = [("all", "all", None)] + [
        ("language", level, pd.Series([q["language"] == level for q in kept]))
        for level in sorted({q["language"] for q in kept})
    ]
    for subgroup, level, members in groups:
        name = ("judge-grounding-corpus", "unsupported_claim_rate", subgroup, level)
        row = row_of(cut, *name)
        for column, value in expected(units, members).items():
            assert close(float(row[column]), value), (subgroup, level, column)
        assert row["n_population"] == (len(kept) if members is None else members.sum())
        assert row["n_population"] < row_of(estimates, *name)["n_population"]
    print(
        f"cutoff {CUTOFF}: programmes below it automated-only and listed in the provenance; "
        "whole-population and language rows match a pandas recomputation on the corrected "
        "programmes alone; rows with nothing left are automated-only; no row dropped - ok"
    )


def check_own_folds(world: dict, root: Path, estimates: pd.DataFrame) -> None:
    """Without a fold file the script draws its own partition, seeded; a short file is refused."""
    exclude = ("--exclude", str(world["exclude_file"]))
    seeded, _, provenance = run(world, root / "seeded", *exclude, folds=False)
    again, _, _ = run(world, root / "seeded-again", *exclude, folds=False)
    other, _, _ = run(world, root / "other-seed", *exclude, "--seed", "1", folds=False)
    assert (
        provenance["folds"]["n_folds"] == 5
        and "seed 0" in provenance["folds"]["source"]
    )
    assert seeded.equals(again)
    # The folds reach the prediction and nothing else: the corrected estimate moves with
    # them, a little, and the two comparators not at all.
    fixed = [c for c in seeded.columns if not c.startswith("dsl") and c != "ess_gain"]
    for frame in (seeded, other):
        assert frame[fixed].equals(estimates[fixed])
        assert not frame["dsl"].equals(estimates["dsl"])
        both = (frame["dsl"] != "") & (estimates["dsl"] != "")
        moved = (
            frame.loc[both, "dsl"].astype(float)
            - estimates.loc[both, "dsl"].astype(float)
        ).abs()
        assert moved.max() < 0.1
    assert not seeded["dsl"].equals(other["dsl"])

    short = root / "short_folds.csv"
    pd.read_csv(world["folds_file"]).iloc[5:].to_csv(short, index=False)
    try:
        run(world, root / "short", "--folds", str(short), folds=False)
    except SystemExit as refusal:
        assert "names no fold for 5 of" in str(refusal)
    else:
        raise AssertionError("a fold file that misses records was accepted")
    print(
        "folds: without a file, a seeded partition - reproducible, and moving only the "
        "corrected estimate; a file that misses records is refused - ok"
    )


def check_balance(world: dict, balance: pd.DataFrame) -> None:
    rows = balance[balance["prediction_id"] == "judge-grounding-corpus"]
    assert set(rows["programme"]) == {*PROGRAMMES, "all"}
    kinds = rows.groupby("variable")["variable_kind"].first()
    assert kinds["unsupported_claim_rate"] == "automated_value"
    assert kinds["conditional_fabrication_rate[numerator]"] == "automated_value"
    assert (
        kinds["n_retrieved_chunks"]
        == kinds["language=de"]
        == kinds["intent=rare"]
        == "covariate"
    )
    kept = [q for q in world["queries"] if q["record_uuid"] not in world["excluded"]]
    for programme in PROGRAMMES:
        row = rows[
            (rows["programme"] == programme)
            & (rows["variable"] == "n_retrieved_chunks")
        ]
        members = [q for q in kept if q["programme"] == programme]
        labelled = [q["k"] for q in members if q["grounding_annotated"]]
        assert row["n_labelled"].item() == len(labelled)
        assert row["n_unlabelled"].item() == len(members) - len(labelled)
        assert close(float(row["mean_labelled"].item()), np.mean(labelled))
        # What chance alone would do to the difference, from the programme's own spread.
        unlabelled = [q["k"] for q in members if not q["grounding_annotated"]]
        chance = np.var(labelled + unlabelled, ddof=1) * (
            1 / len(labelled) + 1 / len(unlabelled)
        )
        spread = np.sqrt((np.var(labelled, ddof=1) + np.var(unlabelled, ddof=1)) / 2)
        assert abs(float(row["smd_se"].item()) - np.sqrt(chance) / spread) < 1e-4
        assert 0 <= float(row["p_value"].item()) <= 1
    pooled = rows[
        (rows["programme"] == "all") & (rows["variable"] == "n_retrieved_chunks")
    ]
    assert pooled["n_labelled"].item() == sum(q["grounding_annotated"] for q in kept)
    assert pooled["n_labelled"].item() + pooled["n_unlabelled"].item() == len(kept)
    assert pooled["status"].item() == "ok" and pooled["p_value"].item() != ""
    print(
        "balance: one row per programme x variable and a pooled one, automated values and "
        "covariates; counts, means and the chance standard error match the generator - ok"
    )


def main() -> int:
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        world = generate(root)
        # The one path the script takes from the workspace layout, not from an argument.
        ec.PREDICTION_OUTPUTS = world["predictions"]
        # The generated workspace has some twenty complete panels a programme. At eight a
        # half, two of its programmes are split for the sensitivity run and one is not.
        dsl_estimates.MIN_CELL_LABELLED = 8
        pg = dsl_estimates.load_pragmata()

        estimates, balance, provenance = run(
            world, root / "out", "--exclude", str(world["exclude_file"])
        )
        again, _, _ = run(
            world, root / "again", "--exclude", str(world["exclude_file"])
        )
        assert estimates.equals(again), "same inputs, different numbers"
        unfiltered, _, unfiltered_provenance = run(world, root / "unfiltered")

        check_rows_and_gaps(estimates)
        check_rates(world, estimates)
        check_retrieval(world, estimates, pg)
        check_pragmata_reuse(world, pg)
        check_exclusions_and_provenance(world, provenance, estimates, unfiltered)
        check_balance(world, balance)
        check_panels_and_programmes(world, root, unfiltered_provenance)

        cut, _, cut_provenance = run(
            world,
            root / "cut",
            "--exclude", str(world["exclude_file"]),
            "--min-labelled", str(CUTOFF),
        )  # fmt: skip
        check_cutoff(world, estimates, cut, cut_provenance)

        # 0 and 1 are the same setting: every programme with a label is corrected.
        off, off_balance, _ = run(
            world,
            root / "off",
            "--exclude", str(world["exclude_file"]),
            "--min-labelled", "0",
        )  # fmt: skip
        unchanged = [c for c in off.columns if c != "min_labelled"]
        assert off[unchanged].equals(estimates[unchanged]) and off_balance.equals(
            balance
        )
        print("cutoff 0: the same estimates and balance table as cutoff 1 - ok")

        check_own_folds(world, root, estimates)

        # A prediction of the annotated population is not something DSL can correct.
        try:
            run(world, root / "refused", "--prediction-id", "ev-generation-annotated")
        except SystemExit as refusal:
            assert "DSL needs 'corpus'" in str(refusal)
        else:
            raise AssertionError("an annotated-population prediction was accepted")
    print("\nall DSL adapter checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
