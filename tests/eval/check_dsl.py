#!/usr/bin/env python3
"""Correctness checks for the DSL estimator - plain asserts, no pytest.

Checks `scripts/eval/dsl_estimator.py` two ways. First on small tables: one whose answer
can be worked out by hand, then arbitrary ones against a unit-at-a-time recomputation that
fits the prediction model itself. Then by simulation: a stratified population is drawn from
a model whose true mean is known, a surrogate that is deliberately wrong is attached, a
random sample within each stratum is labelled, and the estimator is run - 500 times over, so
that bias and interval coverage can be measured rather than argued.

Nothing here touches a file or pragmata: the per-query metrics in the retrieval-shaped
simulation are two toy formulas defined below, standing in for pragmata's. The adapters
that feed real exports and predictions into the estimator have their own check.

Usage:
  .venv/bin/python tests/eval/check_dsl.py            # under a minute
  .venv/bin/python tests/eval/check_dsl.py --reps 100 # quicker, noisier
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "eval"))

import dsl_estimator as dsl
from dsl_estimator import Estimand

# A 95% interval's coverage measured over 500 replications has a Monte Carlo standard error
# of about 0.01, so the accepted band is the nominal level give or take three of those.
COVERAGE_BAND = (0.92, 0.98)
Z95 = 1.959963984540054
NAN = float("nan")


def table(rows: list[tuple]) -> pd.DataFrame:
    """A units table from (stratum, r, y, q) tuples, with unit ids in row order and folds."""
    frame = pd.DataFrame(rows, columns=["stratum", "r", "y", "q"])
    frame.insert(0, "unit_id", [f"u{i:03d}" for i in range(len(frame))])
    return with_folds(frame.astype({"r": bool}))


def with_folds(units: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    return units.assign(fold=dsl.assign_folds(units, seed=seed))


def close(a: float, b: float, tolerance: float = 1e-12) -> bool:
    return abs(a - b) <= tolerance


def check_by_hand() -> None:
    """Two strata and two folds, small enough to do on paper.

    Every labelled unit of fold 0 has y = 1 and every labelled unit of fold 1 has y = 0. A
    model fitted on one fold's labels alone therefore predicts that fold's value whatever
    the unit, so g = 0 on fold 0 (fitted on fold 1) and g = 1 on fold 1: each unit's
    prediction comes from the other fold, and here visibly so.

    Stratum A, 8 units, 4 labelled, pi = 1/2. Pseudo-outcomes g + (r / pi)(y - g):
      fold 0 (g = 0):  two labelled, y = 1 -> 0 + 2(1 - 0) = 2, 2     two unlabelled -> 0, 0
      fold 1 (g = 1):  two labelled, y = 0 -> 1 + 2(0 - 1) = -1, -1   two unlabelled -> 1, 1
    Stratum B, 6 units, 2 labelled, pi = 1/3:
      fold 0:  one labelled, y = 1 -> 3      two unlabelled -> 0, 0
      fold 1:  one labelled, y = 0 -> -2     two unlabelled -> 1, 1
    DSL = (4 + 3) / 14 = 1/2, with squared deviations from it summing to 10 + 13.5, so its
    standard error is sqrt(23.5) / 14. Human-only = (2 + 2 + 3) / (8 + 6) = 1/2. Its
    deviations y - 1/2 average zero in each stratum, so only their scatter counts: four of
    +-1/2 at weight 2 and two of +-1/2 at weight 3, 2^2 * 1 + 3^2 * 1/2 = 8.5, over a weight
    total of 14.
    """
    rows = []
    for stratum, labelled_per_fold in (("A", 2), ("B", 1)):
        for fold in (0, 1):
            rows += [(stratum, True, 1 - fold, 1, fold)] * labelled_per_fold
            rows += [(stratum, False, NAN, 1, fold), (stratum, False, NAN, 0, fold)]
    units = pd.DataFrame(rows, columns=["stratum", "r", "y", "q", "fold"])
    units.insert(0, "unit_id", np.arange(len(units)))
    (row,) = dsl.estimate(units, [Estimand("m", "y", "q")])
    assert close(row["dsl"], 1 / 2), row["dsl"]
    assert close(row["dsl_se"], math.sqrt(23.5) / 14), row["dsl_se"]
    assert close(row["human_only"], 1 / 2), row["human_only"]
    assert close(row["human_only_se"], math.sqrt(8.5) / 14), row["human_only_se"]
    assert close(row["ess_gain"], 8.5 / 23.5)
    # q is 1 on 10 of the 14 units.
    assert close(row["automated_only"], 10 / 14)
    spread = 10 * (4 / 14) ** 2 + 4 * (10 / 14) ** 2
    assert close(row["automated_only_se"], math.sqrt(spread) / 14)
    assert close(row["dsl_ci_low"], 1 / 2 - Z95 * math.sqrt(23.5) / 14, 1e-9)
    assert close(row["dsl_ci_high"], 1 / 2 + Z95 * math.sqrt(23.5) / 14, 1e-9)
    assert (row["n_population"], row["n_labelled"], row["n_uncorrected"]) == (14, 6, 0)
    assert row["status"] == dsl.STATUS_OK

    strata = dsl.strata_table(units)
    assert [s["stratum"] for s in strata] == ["A", "B"]
    assert [s["n_population"] for s in strata] == [8, 6]
    assert [s["n_labelled"] for s in strata] == [4, 2]
    assert close(strata[0]["pi"], 1 / 2) and close(strata[1]["pi"], 1 / 3)
    print(
        "by hand: DSL 1/2 with s.e. sqrt(23.5)/14, human-only 1/2 with s.e. "
        "sqrt(8.5)/14, automated-only 10/14, pi 1/2 and 1/3 - ok"
    )


def reference(
    units: pd.DataFrame, members: pd.Series | None = None, pi_cell: str | None = None
) -> dict:
    """The three estimates and their standard errors, unit at a time, off the formulas.

    g is refitted here, fold by fold, on the labelled units outside the fold - so agreement
    with the estimator also says that it trained on those units and no others.
    """
    cell = ["stratum"] if pi_cell is None else ["stratum", pi_cell]
    pi = units.groupby(cell)["r"].transform("mean").to_numpy()
    labelled = units["r"].to_numpy(dtype=bool)
    y, q = units["y"].to_numpy(dtype=float), units["q"].to_numpy(dtype=float)
    design = np.column_stack(
        [q, pd.get_dummies(units["stratum"]).to_numpy(dtype=float)]
    )
    g = np.empty(len(units))
    for fold in sorted(set(units["fold"])):
        test = (units["fold"] == fold).to_numpy()
        train = labelled & ~test
        if set(y[labelled]) <= {0.0, 1.0}:
            model = LogisticRegression(C=1.0, max_iter=1000).fit(
                design[train], y[train]
            )
            g[test] = model.predict_proba(design[test])[:, 1]
        else:
            model = Ridge(alpha=1.0).fit(design[train], y[train])
            g[test] = np.clip(
                model.predict(design[test]), y[train].min(), y[train].max()
            )

    keep = np.ones(len(units), dtype=bool) if members is None else members.to_numpy()
    n = automated_sum = pseudo_sum = weighted_y = weight_sum = 0.0
    for i in np.flatnonzero(keep):
        n += 1
        automated_sum += q[i]
        pseudo_sum += g[i]
        if labelled[i]:
            pseudo_sum += (y[i] - g[i]) / pi[i]
            weighted_y += y[i] / pi[i]
            weight_sum += 1 / pi[i]
    out = {
        "automated_only": automated_sum / n,
        "dsl": pseudo_sum / n,
        "human_only": weighted_y / weight_sum,
    }
    squares = dict.fromkeys(out, 0.0)
    for i in np.flatnonzero(keep):
        pseudo = g[i] + ((y[i] - g[i]) / pi[i] if labelled[i] else 0.0)
        squares["automated_only"] += (q[i] - out["automated_only"]) ** 2
        squares["dsl"] += (pseudo - out["dsl"]) ** 2
    out["automated_only_se"] = math.sqrt(squares["automated_only"]) / n
    out["dsl_se"] = math.sqrt(squares["dsl"]) / n

    # Human-only, cell by cell of pi: the cell's mean deviation at the size of the cell,
    # the scatter about it at the size of its labelled sample. A labelled unit of the cell
    # outside `members` counts as a deviation of zero.
    variance = 0.0
    for _, block in units.assign(kept=keep).groupby(cell):
        sample = block[block["r"]]
        if sample.empty:
            continue
        deviations = [
            unit.y - out["human_only"] if unit.kept else 0.0
            for unit in sample.itertuples()
        ]
        mean = sum(deviations) / len(sample)
        scatter = sum((d - mean) ** 2 for d in deviations)
        variance += len(block) * mean**2 + (len(block) / len(sample)) ** 2 * scatter
    out["human_only_se"] = math.sqrt(variance) / weight_sum
    return out


def random_units(
    rng: np.random.Generator, n: int = 200, binary: bool = False
) -> pd.DataFrame:
    """An arbitrary table: three strata, uneven labelling, continuous or 0/1 values."""
    stratum = rng.choice(["s1", "s2", "s3"], size=n, p=[0.5, 0.3, 0.2])
    r = rng.random(n) < np.select(
        [stratum == "s1", stratum == "s2"], [0.1, 0.3], default=0.6
    )
    q = rng.random(n)
    y = np.clip(0.5 * q + 0.5 * rng.random(n), 0, 1)
    if binary:
        q, y = (q > 0.5).astype(float), (rng.random(n) < y).astype(float)
    frame = pd.DataFrame(
        {
            "unit_id": [f"u{i:04d}" for i in range(n)],
            "stratum": stratum,
            "r": r,
            "y": np.where(r, y, np.nan),
            "q": q,
            "group": rng.choice(["a", "b"], size=n),
            "half": rng.choice(["low", "high"], size=n),
        }
    )
    return with_folds(frame, seed=int(rng.integers(1000)))


def check_against_reference() -> None:
    """The estimator agrees with the loop on arbitrary tables, per subgroup too."""
    rng = np.random.default_rng(1)
    for trial in range(20):
        units = random_units(rng, binary=trial % 2 == 1)
        pi_cell = "half" if trial % 4 >= 2 else None
        rows = dsl.estimate(
            units, [Estimand("m", "y", "q")], subgroups=("group",), pi_cell=pi_cell
        )
        for row in rows:
            members = (
                None if row["subgroup"] == "all" else units["group"] == row["level"]
            )
            for column, value in reference(units, members, pi_cell).items():
                assert close(row[column], value, 1e-9), (trial, row["level"], column)
    print(
        "reference: estimates and standard errors match a unit-at-a-time loop that refits "
        "g on the labelled units outside each fold - logistic and ridge, pi by stratum and "
        "by a finer cell - ok"
    )


def check_folds() -> None:
    """The fold assignment, and that a unit's own human value never reaches its prediction."""
    units = random_units(np.random.default_rng(2), n=400).drop(columns="fold")
    folds = dsl.assign_folds(units, seed=7)
    assert folds.index.equals(units.index) and set(folds) == set(range(dsl.N_FOLDS))
    assert folds.equals(dsl.assign_folds(units, seed=7))
    shuffled = units.sample(frac=1.0, random_state=0)
    assert dsl.assign_folds(shuffled, seed=7).sort_index().equals(folds)
    assert not folds.equals(dsl.assign_folds(units, seed=8))
    # Every fold holds its share of every stratum's labelled and unlabelled units.
    counts = pd.crosstab([units["stratum"], units["r"]], folds)
    assert (counts.max(axis=1) - counts.min(axis=1) <= 1).all()

    # Out of fold. Raise the human value of fold 0's labelled units by c: fold 0's own
    # predictions were fitted without them and do not move, so its mean pseudo-outcome
    # moves by exactly c x (their weights' sum) / (the fold's size).
    units["fold"] = folds
    estimands = [Estimand("m", "y", "q")]
    by_fold = {
        row["level"]: row for row in dsl.estimate(units, estimands, subgroups=("fold",))
    }
    shift = 0.01
    moved = units.copy()
    inside = moved["r"] & (moved["fold"] == 0)
    moved.loc[inside, "y"] += shift
    moved_by_fold = {
        row["level"]: row for row in dsl.estimate(moved, estimands, subgroups=("fold",))
    }
    pi = units.groupby("stratum")["r"].transform("mean")
    expected = shift * (1 / pi[inside]).sum() / (units["fold"] == 0).sum()
    assert close(moved_by_fold["0"]["dsl"] - by_fold["0"]["dsl"], expected, 1e-9)
    # The other folds' models did see those units, and their rows move.
    assert all(
        moved_by_fold[k]["dsl"] != by_fold[k]["dsl"] for k in ("1", "2", "3", "4")
    )

    # A unit without a fold, or a fold holding every labelled unit, is refused.
    for broken in (
        units.assign(fold=units["fold"].where(units.index != 3)),
        units.assign(fold=np.where(units["r"], 0, units["fold"])),
    ):
        try:
            dsl.estimate(broken, estimands)
        except ValueError:
            continue
        raise AssertionError("a table that cannot be cross-fitted was accepted")
    print(
        "folds: seeded, independent of row order, balanced within stratum x labelled; a "
        "fold's predictions do not move with its own human values - ok"
    )


def check_determinism() -> None:
    """Same table, same numbers - whatever order the rows arrive in."""
    units = random_units(np.random.default_rng(2))
    estimands = [Estimand("m", "y", "q")]
    first = dsl.estimate(units, estimands, subgroups=("group",))
    again = dsl.estimate(units, estimands, subgroups=("group",))
    shuffled = dsl.estimate(
        units.sample(frac=1.0, random_state=0), estimands, subgroups=("group",)
    )
    assert pd.DataFrame(first).equals(pd.DataFrame(again))
    assert pd.DataFrame(first).equals(pd.DataFrame(shuffled))
    print(
        "determinism: no randomness in the estimate, and independent of row order - ok"
    )


def check_flags() -> None:
    """Missing labels are flagged, never papered over, and never mixed into an estimate."""
    in_a = [("A", i < 10, i % 2 if i < 10 else NAN, (i // 2) % 2) for i in range(40)]
    units = table(in_a + [("B", False, NAN, i % 3 == 0) for i in range(20)])
    units["group"] = ["x"] * 5 + ["y"] * 5 + ["x"] * 15 + ["z"] * 15 + ["w"] * 20
    estimands = [Estimand("m", "y", "q")]
    rows = {
        (r["subgroup"], r["level"]): r
        for r in dsl.estimate(units, estimands, subgroups=("group",))
    }

    # Stratum B has no labelled unit. Its 20 units are in none of the three estimates, so
    # the row is, number for number, the one stratum A gives on its own: the human-only and
    # DSL estimates describe the same units, and `ess_gain` compares like with like.
    overall = rows[("all", "all")]
    assert overall["status"] == dsl.STATUS_PARTLY_UNCORRECTED
    assert (overall["n_population"], overall["n_uncorrected"]) == (40, 20)
    (alone,) = dsl.estimate(units[units["stratum"] == "A"], estimands)
    assert alone["status"] == dsl.STATUS_OK and alone["n_uncorrected"] == 0
    for column, value in alone.items():
        if column not in ("status", "n_uncorrected"):
            assert overall[column] == value, column

    # Level z has units in the labelled stratum but no labelled one, level w none outside
    # the unlabelled stratum. Either way: the automated estimate, and nothing dressed up as
    # a corrected one - a mean of predictions with no label behind it is not a correction.
    for level, n_population, n_uncorrected in (("z", 15, 0), ("w", 20, 20)):
        row = rows[("group", level)]
        assert row["status"] == dsl.STATUS_UNCORRECTED
        assert (row["n_labelled"], row["n_population"]) == (0, n_population)
        assert row["n_uncorrected"] == n_uncorrected
        members = units["group"] == level
        assert close(row["automated_only"], units.loc[members, "q"].mean())
        assert not np.isnan(row["automated_only_ci_low"])
        for column in ("human_only", "dsl", "dsl_se", "dsl_ci_low", "ess_gain"):
            assert np.isnan(row[column]), column

    # Level y sits wholly inside the labelled stratum.
    assert rows[("group", "y")]["status"] == dsl.STATUS_OK

    # A conditional rate where the condition never holds has no denominator.
    units["never"] = 0.0
    (ratio,) = dsl.estimate(units, [Estimand("ratio", "y", "q", "never", "never")])
    assert ratio["status"] == dsl.STATUS_NO_DENOMINATOR
    assert np.isnan(ratio["dsl"]) and np.isnan(ratio["automated_only"])
    print(
        "flags: unlabelled stratum left out of all three estimates (partly_uncorrected); "
        "no labelled unit -> uncorrected_no_labels, automated-only alone; empty "
        "denominator flagged - ok"
    )


def check_min_labelled() -> None:
    """A stratum below the cutoff is treated exactly as one with no labels: left out."""
    units = table(
        [("A", i < 10, i % 2 if i < 10 else NAN, (i // 2) % 2) for i in range(40)]
        + [("B", i < 3, i % 2 if i < 3 else NAN, i % 3 == 0) for i in range(30)]
        + [("C", False, NAN, i % 4 == 0) for i in range(20)]
    )
    units["name"] = units["stratum"]
    units["group"] = (["x"] * 5 + ["y"] * 35) + ["y"] * 30 + ["z"] * 20
    estimands = [Estimand("m", "y", "q")]

    def run(**options) -> list[dict]:
        return dsl.estimate(units, estimands, subgroups=("name", "group"), **options)

    # Off by default, and 0 and 1 are both "off": a stratum needs one label to be corrected
    # at all.
    default = pd.DataFrame(run())
    assert pd.DataFrame(run(min_labelled=0)).equals(default)
    assert pd.DataFrame(run(min_labelled=1)).equals(default)
    assert set(default["status"]) == {
        dsl.STATUS_OK,
        dsl.STATUS_PARTLY_UNCORRECTED,
        dsl.STATUS_UNCORRECTED,
    }

    rows = {(r["subgroup"], r["level"]): r for r in run(min_labelled=5)}
    # B's three labels are too few. The whole-population row is now stratum A's alone -
    # human-only, automated-only and DSL on the same 40 units, g fitted on A's labels and
    # not on B's - and says what it left out.
    overall = rows[("all", "all")]
    assert overall["status"] == dsl.STATUS_PARTLY_UNCORRECTED
    assert (overall["n_population"], overall["n_labelled"]) == (40, 10)
    assert overall["n_uncorrected"] == 50
    (alone,) = dsl.estimate(units[units["stratum"] == "A"], estimands)
    for column, value in alone.items():
        if column not in ("status", "n_uncorrected"):
            assert overall[column] == value, column

    # B keeps its row: the automated estimate with its interval, its counts, and no
    # human-only or corrected number to be tempted by. C, with no label, as before.
    thin, bare = rows[("name", "B")], rows[("name", "C")]
    assert thin["status"] == dsl.STATUS_BELOW_MIN
    assert bare["status"] == dsl.STATUS_UNCORRECTED
    for row, stratum, n_labelled in ((thin, "B", 3), (bare, "C", 0)):
        members = units["stratum"] == stratum
        assert (row["n_population"], row["n_labelled"]) == (members.sum(), n_labelled)
        assert row["n_uncorrected"] == members.sum()
        assert close(row["automated_only"], units.loc[members, "q"].mean())
        assert row["automated_only_ci_low"] < row["automated_only_ci_high"]
        for column in ("human_only", "human_only_se", "dsl", "dsl_ci_low", "ess_gain"):
            assert np.isnan(row[column]), column

    # A subgroup across strata keeps its corrected part (y: 35 units of A) and counts the
    # rest; one that lies wholly outside (z, in C) is automated-only.
    assert rows[("group", "x")]["status"] == dsl.STATUS_OK
    across = rows[("group", "y")]
    assert across["status"] == dsl.STATUS_PARTLY_UNCORRECTED
    assert (across["n_population"], across["n_uncorrected"]) == (35, 30)
    assert rows[("group", "z")]["status"] == dsl.STATUS_UNCORRECTED
    print(
        "min_labelled: off at 0 and 1; a stratum below it is left out of every estimate "
        "and keeps an automated-only row (below_min_labelled) - ok"
    )


def check_intervals() -> None:
    """No interval where there is nothing to estimate a variance from; pi by a finer cell."""
    # One labelled unit in a subgroup: its estimates exist, a variance from one unit does
    # not. No human-only or DSL interval, and no gain.
    units = table([("A", i < 10, i % 2, (i // 3) % 2) for i in range(60)])
    units["group"] = ["one"] + ["rest"] * 59
    rows = dsl.estimate(units, [Estimand("m", "y", "q")], subgroups=("group",))
    one = next(row for row in rows if row["level"] == "one")
    assert one["status"] == dsl.STATUS_OK and one["n_labelled"] == 1
    assert not np.isnan(one["dsl"]) and not np.isnan(one["human_only"])
    for column in (
        "dsl_se",
        "dsl_ci_low",
        "human_only_se",
        "human_only_ci_high",
        "ess_gain",
    ):
        assert np.isnan(one[column]), column

    # Labelled values that are all alike: every deviation is zero, which is no measurement
    # of precision. No zero-width interval is printed, and no gain is computed from it -
    # whether the deviations come out as exactly zero (a 0/1 value) or as rounding error
    # around it (three sevenths, weighted and averaged).
    for value in (1, 3 / 7):
        alike = table(
            [("A", i < 30, value, (i % 4) / 3) for i in range(90)]
            + [("B", i < 31, value, (i % 5) / 4) for i in range(60)]
        )
        (row,) = dsl.estimate(alike, [Estimand("m", "y", "q")])
        assert close(row["human_only"], value) and close(row["dsl"], value)
        assert not np.isnan(row["automated_only_ci_low"])
        for column in (
            "human_only_se",
            "human_only_ci_low",
            "dsl_se",
            "dsl_ci_high",
            "ess_gain",
        ):
            assert np.isnan(row[column]), (value, column)

    # pi by a finer cell than the stratum. A column that does not split a stratum changes
    # nothing; one that does must leave a labelled unit in every cell, or pi would be 0.
    units = random_units(np.random.default_rng(5))
    estimands = [Estimand("m", "y", "q")]
    units["same"] = "x"
    plain = pd.DataFrame(dsl.estimate(units, estimands))
    assert pd.DataFrame(dsl.estimate(units, estimands, pi_cell="same")).equals(plain)
    units["cell"] = np.where(units["r"], "seen", "unseen")
    try:
        dsl.estimate(units, estimands, pi_cell="cell")
    except ValueError:
        pass
    else:
        raise AssertionError("a cell with no labelled unit was given a pi")
    print(
        "intervals: none from a single labelled unit or from values that are all alike, "
        "and no gain without both; pi by cell refuses a cell with no labelled unit - ok"
    )


def check_balance() -> None:
    """The balance table finds a planted imbalance and stays quiet where there is none."""
    rng = np.random.default_rng(3)
    n = 4000
    r = rng.random(n) < 0.25
    units = pd.DataFrame(
        {
            "unit_id": np.arange(n),
            "stratum": np.repeat(["A", "B"], n // 2),
            "r": r,
            # Balanced in both strata.
            "even": rng.normal(size=n),
            # In stratum B the labelled units sit one standard deviation higher.
            "tilted": rng.normal(size=n)
            + np.where(r, 1.0, 0.0) * np.repeat([0, 1], n // 2),
            "constant": 1.0,
        }
    )
    rows = {
        (r["stratum"], r["variable"]): r
        for r in dsl.balance(units, ["even", "tilted", "constant"])
    }
    assert abs(rows[("A", "even")]["smd"]) < 0.15
    assert abs(rows[("B", "even")]["smd"]) < 0.15
    assert abs(rows[("A", "tilted")]["smd"]) < 0.15
    assert 0.85 < rows[("B", "tilted")]["smd"] < 1.15
    assert rows[("A", "constant")]["smd"] == 0.0
    assert (
        rows[("A", "even")]["n_labelled"] + rows[("A", "even")]["n_unlabelled"]
        == n // 2
    )

    few = table([("A", True, 1, 1), ("A", False, NAN, 0), ("A", False, NAN, 1)])
    row, _pooled = dsl.balance(few, ["q"])
    assert row["status"] == dsl.BALANCE_TOO_FEW and np.isnan(row["smd"])

    # The planted lean is far outside what chance allows, in its stratum and pooled; the
    # balanced column is inside it.
    assert rows[("B", "tilted")]["p_value"] < 1e-6
    assert rows[("all", "tilted")]["p_value"] < 1e-6
    assert 0.4 < rows[("all", "tilted")]["smd"] < 0.6
    assert abs(rows[("all", "even")]["smd"]) < 3 * rows[("all", "even")]["smd_se"]
    assert rows[("all", "even")]["n_labelled"] == r.sum()

    # What chance allows, measured. Labelling is random here, at the labelled counts of a
    # small study: an |smd| above the usual 0.1 turns up in a third of the rows or more, so
    # it cannot be read as imbalance on its own, while p_value falls under 0.05 about one
    # time in twenty, as it should.
    sizes, n_labelled = np.array([130, 220, 110, 210]), np.array([33, 70, 40, 68])
    stratum = np.repeat(np.arange(len(sizes)), sizes)
    collected = []
    for _ in range(300):
        frame = pd.DataFrame(
            {
                "unit_id": np.arange(len(stratum)),
                "stratum": stratum,
                "r": label_at_random(rng, stratum, n_labelled),
                "flag": (rng.random(len(stratum)) < 0.2).astype(float),
                "score": rng.normal(size=len(stratum)),
            }
        )
        collected += dsl.balance(frame, ["flag", "score"])
    drawn = pd.DataFrame(collected)
    single = drawn[drawn["stratum"] != "all"]
    whole = drawn[drawn["stratum"] == "all"]
    beyond = (single["smd"].abs() > 0.1).mean()
    assert beyond > 0.3
    assert 0.02 < (single["p_value"] < 0.05).mean() < 0.08
    assert 0.02 < (whole["p_value"] < 0.05).mean() < 0.09
    assert 0.9 < (single["smd"] / single["smd_se"]).std() < 1.1

    print(
        f"balance: planted 1-SD imbalance read as smd {rows[('B', 'tilted')]['smd']:.2f} "
        f"(p < 1e-6); under random labelling |smd| > 0.1 in {beyond:.0%} of rows and "
        f"p < 0.05 in {(single['p_value'] < 0.05).mean():.1%} - ok"
    )


# --- simulation ------------------------------------------------------------------------

# Four strata with very different outcome rates AND very different labelling rates, the
# most heavily labelled being the ones where the outcome is commonest. A labelled sample
# pooled without weights is therefore badly off, which is what check 5 needs.
SIZES = np.array([600, 400, 300, 200])
N_LABELLED = np.array([60, 60, 90, 100])  # pi = 0.10, 0.15, 0.30, 0.50
RATE = np.array([0.20, 0.35, 0.55, 0.75])
GROUP_B_SHARE = 0.4
GROUP_B_LIFT = 0.10
# The conditional rate: P(condition) and P(event | condition) per stratum.
CONDITION = np.array([0.50, 0.60, 0.70, 0.80])
EVENT = np.array([0.15, 0.20, 0.25, 0.30])


def flip(
    rng, truth: np.ndarray, sensitivity: float, false_positive: float
) -> np.ndarray:
    """A noisy copy of a 0/1 array: right on positives at one rate, wrong on negatives at another."""
    return np.where(
        truth == 1,
        rng.random(truth.shape) < sensitivity,
        rng.random(truth.shape) < false_positive,
    ).astype(float)


def label_at_random(rng, stratum: np.ndarray, n_labelled: np.ndarray) -> np.ndarray:
    """A fixed number of units labelled per stratum, chosen uniformly at random within it."""
    r = np.zeros(len(stratum), dtype=bool)
    for code, n in enumerate(n_labelled):
        r[rng.choice(np.flatnonzero(stratum == code), size=n, replace=False)] = True
    return r


def draw_rates(rng, n_labelled: np.ndarray = N_LABELLED) -> pd.DataFrame:
    """One simulated population for the rate, ratio and subgroup checks."""
    stratum = np.repeat(np.arange(len(SIZES)), SIZES)
    n = len(stratum)
    in_b = rng.random(n) < GROUP_B_SHARE
    y = (rng.random(n) < RATE[stratum] + GROUP_B_LIFT * in_b).astype(float)
    condition = (rng.random(n) < CONDITION[stratum]).astype(float)
    event = condition * (rng.random(n) < EVENT[stratum])
    condition_q = flip(rng, condition, 0.95, 0.20)
    r = label_at_random(rng, stratum, n_labelled)
    return pd.DataFrame(
        {
            "unit_id": np.arange(n),
            "stratum": stratum,
            "group": np.where(in_b, "B", "A"),
            "r": r,
            "y": np.where(r, y, np.nan),
            # Informative but biased: it over-predicts the positive class.
            "q_informative": flip(rng, y, 0.98, 0.12),
            # Uninformative the way a collapsed classifier is: always the majority answer.
            "q_constant": 1.0,
            # Uninformative AND noisy: a coin toss that ignores the unit.
            "q_coin": (rng.random(n) < 0.5).astype(float),
            "y_num": np.where(r, event, np.nan),
            "y_den": np.where(r, condition, np.nan),
            "q_num": condition_q * flip(rng, event, 0.80, 0.25),
            "q_den": condition_q,
            # What a pooled, unweighted mean of the labelled units would report.
            "_y_all": y,
        }
    )


RATE_ESTIMANDS = [
    Estimand("informative", "y", "q_informative"),
    Estimand("constant", "y", "q_constant"),
    Estimand("coin", "y", "q_coin"),
    Estimand("ratio", "y_num", "q_num", "y_den", "q_den"),
]

SHARES = SIZES / SIZES.sum()
RATE_TRUTH = {
    ("informative", "all"): float(SHARES @ (RATE + GROUP_B_LIFT * GROUP_B_SHARE)),
    ("informative", "A"): float(SHARES @ RATE),
    ("informative", "B"): float(SHARES @ (RATE + GROUP_B_LIFT)),
    ("ratio", "all"): float(SHARES @ (CONDITION * EVENT) / (SHARES @ CONDITION)),
}
RATE_TRUTH[("constant", "all")] = RATE_TRUTH[("coin", "all")] = RATE_TRUTH[
    ("informative", "all")
]

# Retrieval-shaped: a query has K chunks, each relevant or not, and a per-query metric is a
# function of the whole panel. The human value exists only where the panel was completed.
PANEL_SIZES = np.array([500, 400, 300])
PANEL_COMPLETE = np.array([40, 60, 90])
PANEL_RATE = np.array([0.20, 0.40, 0.60])
K_VALUES = np.array([3, 5, 8])
K_PROBS = np.array([0.3, 0.5, 0.2])


def precision(chunks: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Toy per-query metric: share of a query's chunks that are relevant."""
    return (chunks * present).sum(axis=1) / present.sum(axis=1)


def hit(chunks: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Toy per-query metric: whether any chunk is relevant - not linear in the labels."""
    return ((chunks * present).sum(axis=1) > 0).astype(float)


def draw_panels(rng) -> pd.DataFrame:
    """One simulated population of queries with per-query metric values."""
    stratum = np.repeat(np.arange(len(PANEL_SIZES)), PANEL_SIZES)
    n = len(stratum)
    k = rng.choice(K_VALUES, size=n, p=K_PROBS)
    present = np.arange(K_VALUES.max())[None, :] < k[:, None]
    human = (rng.random(present.shape) < PANEL_RATE[stratum][:, None]).astype(float)
    automated = flip(rng, human, 0.85, 0.15)
    r = label_at_random(rng, stratum, PANEL_COMPLETE)
    return pd.DataFrame(
        {
            "unit_id": np.arange(n),
            "stratum": stratum,
            "r": r,
            "y_precision": np.where(r, precision(human, present), np.nan),
            "q_precision": precision(automated, present),
            "y_hit": np.where(r, hit(human, present), np.nan),
            "q_hit": hit(automated, present),
        }
    )


PANEL_ESTIMANDS = [
    Estimand("precision", "y_precision", "q_precision"),
    Estimand("hit", "y_hit", "q_hit"),
]
PANEL_SHARES = PANEL_SIZES / PANEL_SIZES.sum()
PANEL_TRUTH = {
    ("precision", "all"): float(PANEL_SHARES @ PANEL_RATE),
    ("hit", "all"): float(
        PANEL_SHARES @ (1 - ((1 - PANEL_RATE)[:, None] ** K_VALUES[None, :]) @ K_PROBS)
    ),
}


def simulate(draw, estimands, subgroups, reps: int, seed: int) -> pd.DataFrame:
    """Run the estimator on `reps` fresh populations; one row per replication x estimate."""
    rng = np.random.default_rng(seed)
    collected = []
    for rep in range(reps):
        units = with_folds(draw(rng), seed=rep)
        for row in dsl.estimate(units, estimands, subgroups=subgroups):
            row["rep"] = rep
            collected.append(row)
        if "_y_all" in units:
            collected.append(
                {
                    "rep": rep,
                    "metric": "pooled_unweighted",
                    "level": "all",
                    "dsl": units.loc[units["r"], "_y_all"].mean(),
                }
            )
    return pd.DataFrame(collected)


def summarise(results: pd.DataFrame, metric: str, level: str, truth: float) -> dict:
    """Bias, spread and interval coverage of the three estimators against a known truth."""
    rows = results[(results["metric"] == metric) & (results["level"] == level)]
    reps = len(rows)
    out = {"reps": reps, "truth": truth}
    for name in ("human_only", "automated_only", "dsl"):
        values = rows[name]
        out[f"{name}_bias"] = values.mean() - truth
        out[f"{name}_sd"] = values.std(ddof=1)
        out[f"{name}_mcse"] = values.std(ddof=1) / np.sqrt(reps)
        covered = (rows[f"{name}_ci_low"] <= truth) & (truth <= rows[f"{name}_ci_high"])
        out[f"{name}_coverage"] = covered.mean()
    out["gain_empirical"] = (out["human_only_sd"] / out["dsl_sd"]) ** 2
    out["gain_reported"] = rows["ess_gain"].median()
    out["se_reported"] = rows["dsl_se"].mean()
    return out


def report(title: str, s: dict) -> None:
    print(f"\n{title}  (truth {s['truth']:.4f}, {s['reps']} replications)")
    for name in ("human_only", "automated_only", "dsl"):
        print(
            f"  {name:<15} bias {s[f'{name}_bias']:+.4f} (MC s.e. {s[f'{name}_mcse']:.4f})"
            f"   sd {s[f'{name}_sd']:.4f}   95% coverage {s[f'{name}_coverage']:.3f}"
        )
    print(
        f"  ESS gain: empirical variance ratio {s['gain_empirical']:.2f}, "
        f"median reported {s['gain_reported']:.2f}"
    )
    print(
        f"  DSL s.e.: empirical {s['dsl_sd']:.4f}, mean reported {s['se_reported']:.4f}"
    )


def unbiased(s: dict, name: str) -> bool:
    """Within three Monte Carlo standard errors of the truth."""
    return abs(s[f"{name}_bias"]) < 3 * s[f"{name}_mcse"]


def covers(s: dict, name: str) -> bool:
    return COVERAGE_BAND[0] <= s[f"{name}_coverage"] <= COVERAGE_BAND[1]


def se_is_right(s: dict) -> bool:
    """The reported standard error is, on average, the estimate's actual spread."""
    return abs(s["se_reported"] / s["dsl_sd"] - 1) < 0.10


def check_rates(reps: int) -> None:
    results = simulate(draw_rates, RATE_ESTIMANDS, ("group",), reps, seed=20260101)

    # 1. A biased surrogate: automated-only is off, DSL is not.
    informative = summarise(
        results, "informative", "all", RATE_TRUTH[("informative", "all")]
    )
    report("1/2/5. label rate, informative but biased surrogate", informative)
    assert informative["automated_only_bias"] > 0.05
    assert unbiased(informative, "dsl")
    # 2. The interval covers the truth about as often as it claims, and the sandwich
    # standard error is what the estimator actually does.
    assert covers(informative, "dsl")
    assert covers(informative, "human_only")
    assert se_is_right(informative)

    # 5. Unequal labelling rates: pooling the labelled units without weights is badly
    # biased here; the design-weighted human-only estimate is not.
    pooled = results[results["metric"] == "pooled_unweighted"]["dsl"]
    pooled_bias = pooled.mean() - RATE_TRUTH[("informative", "all")]
    print(f"  pooled unweighted mean of the labelled units: bias {pooled_bias:+.4f}")
    assert pooled_bias > 0.10
    assert unbiased(informative, "human_only")

    # 3. What the surrogate is worth. Informative: well above 1. Constant (a collapsed
    # classifier) or a coin toss: the model learns to ignore it and predicts the stratum's
    # own rate, so DSL is as precise as the labelled sample and no less - where adding back
    # the raw surrogate's error would cost half the sample's worth with the coin.
    #
    # The reported gain says the same, which it would not if the human-only variance
    # charged the labelled sample for the spread between strata: these differ widely.
    constant = summarise(results, "constant", "all", RATE_TRUTH[("constant", "all")])
    coin = summarise(results, "coin", "all", RATE_TRUTH[("coin", "all")])
    report("3. label rate, constant surrogate", constant)
    report("3. label rate, coin-toss surrogate", coin)
    assert informative["gain_empirical"] > 1.5 and informative["gain_reported"] > 1.5
    for worthless in (constant, coin):
        assert 0.93 < worthless["gain_empirical"] < 1.07
        assert 0.95 < worthless["gain_reported"] < 1.05
        assert unbiased(worthless, "dsl") and covers(worthless, "dsl")
        assert se_is_right(worthless)

    # 4. A conditional rate as the ratio of two corrected means.
    ratio = summarise(results, "ratio", "all", RATE_TRUTH[("ratio", "all")])
    report("4. conditional rate (ratio of two corrected means)", ratio)
    assert abs(ratio["automated_only_bias"]) > 0.03
    assert unbiased(ratio, "dsl")
    assert covers(ratio, "dsl")
    assert se_is_right(ratio)

    # 6 (simulated half). A subgroup that cuts across strata is corrected too - with the
    # informative surrogate and with the worthless one, where its gain is again about 1.
    for level in ("A", "B"):
        group = summarise(
            results, "informative", level, RATE_TRUTH[("informative", level)]
        )
        report(f"6. subgroup {level} of the label rate", group)
        assert group["automated_only_bias"] > 0.05
        assert unbiased(group, "dsl")
        assert covers(group, "dsl")
        assert se_is_right(group)
        flat = summarise(results, "constant", level, RATE_TRUTH[("informative", level)])
        assert unbiased(flat, "dsl") and covers(flat, "dsl")
        assert (
            0.90 < flat["gain_empirical"] < 1.10 and 0.93 < flat["gain_reported"] < 1.07
        )
        print(
            f"  constant surrogate, subgroup {level}: gain empirical "
            f"{flat['gain_empirical']:.2f}, reported {flat['gain_reported']:.2f}"
        )


def check_small_stratum(reps: int) -> None:
    """Few labels in a large stratum: still unbiased, the interval a little short.

    The same population, but the stratum holding 40% of the units has 8 labelled units
    instead of 60. `sweep_dsl_min_labelled.py` walks this count from 5 to 120 for several
    kinds of metric, and is where the script's cutoff on labelled records per programme
    comes from; this is the one point of it kept under an assert.
    """
    few = np.array([8, 40, 75, 100])
    results = simulate(
        lambda rng: draw_rates(rng, few), RATE_ESTIMANDS[:1], (), reps, seed=20260303
    )
    s = summarise(results, "informative", "all", RATE_TRUTH[("informative", "all")])
    report("8 labelled units in the stratum holding 40% of the population", s)
    assert unbiased(s, "dsl")
    assert 0.85 <= s["dsl_coverage"] <= COVERAGE_BAND[1]


def check_per_query(reps: int) -> None:
    """7. Per-query metrics, the human value present only for completed panels."""
    results = simulate(draw_panels, PANEL_ESTIMANDS, (), reps, seed=20260202)
    for metric in ("precision", "hit"):
        s = summarise(results, metric, "all", PANEL_TRUTH[(metric, "all")])
        report(f"7. per-query metric: {metric}", s)
        assert abs(s["automated_only_bias"]) > 0.02
        assert unbiased(s, "dsl")
        assert covers(s, "dsl")
        assert se_is_right(s)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--reps",
        type=int,
        default=500,
        help="Simulated replications per scenario (default 500).",
    )
    args = ap.parse_args()

    check_by_hand()
    check_against_reference()
    check_folds()
    check_determinism()
    check_flags()
    check_min_labelled()
    check_intervals()
    check_balance()
    check_rates(args.reps)
    check_per_query(args.reps)
    check_small_stratum(args.reps)
    print("\nall DSL estimator checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
