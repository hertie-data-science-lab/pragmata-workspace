#!/usr/bin/env python3
"""Where the DSL cutoff on labelled records per programme comes from - a simulation sweep.

`scripts/eval/dsl_estimates.py` corrects a programme only if it has at least MIN_LABELLED
labelled records. This is the evidence for that number, and for what it does not buy.

One stratum holding 40% of a simulated population is given 5, 10, ... 120 labelled units;
the other two are labelled well enough (150 each) not to be the problem. For each count the
script measures how often a nominal 95% interval for the DSL estimate contains the truth -
for the whole population (`all`), and for the thin stratum's own row (`own`), which is the
hardest case a cutoff lets through. Five metrics, chosen to include the place intervals fail:

    rate            a 0/1 label near 0.3; the surrogate is wrong on about one unit in ten
    precision       a per-query share of relevant chunks, near 0.25
    hit             a per-query 0/1 "any relevant chunk", near 0.75
    rare rate       a 0/1 label near 0.03; the surrogate reports more than twice that
    hit near 1      a per-query 0/1 near 0.94; the surrogate says 1 almost always

The last two sit where a normal interval for a proportion is known to fail whatever the
estimator: a few dozen labelled units hold one or two of the rare outcome, or none.

Three intervals:

    normal          the one the script writes: DSL estimate +/- 1.96 sandwich standard errors
    logit           the same standard error taken to the logit scale and the interval mapped
                    back, which keeps it inside 0 to 1 - the form the paper's own moment
                    equation, written for a logistic regression, would give. Undefined where
                    the estimate is not strictly between 0 and 1. Evaluated here and NOT
                    implemented in the estimator
    human-only      the labelled sample's own interval, as the script writes it - the yardstick
                    for whether a shortfall is DSL's or the sample's

The criterion for the cutoff: the smallest count swept at which the normal interval covers
at least COVERAGE_BAND's lower edge (0.92, what `check_dsl.py` accepts as an interval
holding its level), on both rows, for the three metrics away from a bound. The assert is
that MIN_LABELLED meets it within Monte Carlo error. The other two metrics are reported and
not asserted on: for them no count a programme here is likely to have is enough, which is a
limit of normal intervals on rare outcomes and not something a cutoff can fix.

Coverage over R replications has a Monte Carlo standard error of sqrt(p (1 - p) / R): about
0.010 at the default 600 and p = 0.93.

Usage:
  .venv/bin/python tests/eval/sweep_dsl_min_labelled.py             # about 3 minutes
  .venv/bin/python tests/eval/sweep_dsl_min_labelled.py --reps 200  # quicker, noisier
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import special, stats

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS / "eval"))
sys.path.insert(0, str(SCRIPTS / "lib"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_dsl as sim
import dsl_estimator as dsl
from dsl_estimates import MIN_LABELLED
from dsl_estimator import Estimand

SWEEP = (5, 10, 20, 30, 40, 50, 80, 120)
CRITERION = sim.COVERAGE_BAND[0]
# The thin stratum first; the other two are well labelled throughout.
SIZES = np.array([600, 450, 450])
WELL_LABELLED = 150
STRATUM = np.repeat(np.arange(len(SIZES)), SIZES)
SHARES = SIZES / SIZES.sum()
THIN = 0
Z = stats.norm.ppf(0.975)
CHUNKS = 7


def units_table(rng, n_thin: int, columns: dict) -> pd.DataFrame:
    """The units in stratum order, a random `n_thin` of the thin stratum labelled."""
    r = sim.label_at_random(rng, STRATUM, [n_thin, WELL_LABELLED, WELL_LABELLED])
    frame = pd.DataFrame(
        {
            "unit_id": np.arange(len(STRATUM)),
            "stratum": STRATUM,
            "name": STRATUM,
            "r": r,
        }
    )
    for name, values in columns.items():
        frame[name] = np.where(r, values, np.nan) if name.startswith("y") else values
    return frame


def draw_rate(
    rng, n_thin: int, rate: np.ndarray, sensitivity: float, false_positive: float
):
    """A 0/1 label per unit and a surrogate that is wrong at the two given rates."""
    y = (rng.random(len(STRATUM)) < rate[STRATUM]).astype(float)
    q = sim.flip(rng, y, sensitivity, false_positive)
    return units_table(rng, n_thin, {"y": y, "q": q})


def draw_panels(rng, n_thin: int, rate: np.ndarray):
    """A panel of chunks per unit, each relevant at the stratum's rate; two per-unit metrics."""
    k = rng.choice(sim.K_VALUES, size=len(STRATUM), p=sim.K_PROBS)
    present = np.arange(sim.K_VALUES.max())[None, :] < k[:, None]
    human = (rng.random(present.shape) < rate[STRATUM][:, None]).astype(float)
    automated = sim.flip(rng, human, 0.85, 0.15)
    return units_table(
        rng,
        n_thin,
        {
            "y_precision": sim.precision(human, present),
            "q_precision": sim.precision(automated, present),
            "y_hit": sim.hit(human, present),
            "q_hit": sim.hit(automated, present),
        },
    )


def high_hits(rng, rate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(human, automated) 0/1 "any relevant chunk of seven", the human one near 1.

    A unit's chunks are relevant at a rate of its own, spread around its stratum's, so a
    few units have nothing relevant at all. The surrogate flags one chunk in seven wrongly
    and therefore reports a hit for nearly all of those too: its errors are few and all one
    way.
    """
    own = np.clip(rng.beta(2, 2, len(rate)) * 2 * rate, 0, 1)
    human = (rng.random((len(rate), CHUNKS)) < own[:, None]).astype(float)
    automated = sim.flip(rng, human, 0.85, 0.15)
    return human.max(axis=1), automated.max(axis=1)


def draw_high_hits(rng, n_thin: int, rate: np.ndarray):
    y, q = high_hits(rng, rate[STRATUM])
    return units_table(rng, n_thin, {"y": y, "q": q})


def hit_rate(rate: np.ndarray) -> np.ndarray:
    return (1 - (1 - rate)[:, None] ** sim.K_VALUES[None, :]) @ sim.K_PROBS


RATE, RARE = np.array([0.30, 0.35, 0.40]), np.array([0.03, 0.03, 0.04])
PANEL, PANEL_HIGH = np.array([0.25, 0.35, 0.45]), np.array([0.55, 0.57, 0.60])
# The high hit rate has no closed form; a large draw stands in for it.
HIGH_TRUTH = np.array(
    [
        high_hits(np.random.default_rng(1), np.full(400_000, rate))[0].mean()
        for rate in PANEL_HIGH
    ]
)
# (draw, [(metric name, estimand, truth per stratum, are the surrogate's errors rare)])
SCENARIOS = [
    (
        lambda rng, n: draw_rate(rng, n, RATE, 0.98, 0.12),
        [("rate", Estimand("m", "y", "q"), RATE, False)],
    ),
    (
        lambda rng, n: draw_panels(rng, n, PANEL),
        [
            (
                "precision",
                Estimand("p", "y_precision", "q_precision"),
                PANEL,
                False,
            ),
            ("hit", Estimand("h", "y_hit", "q_hit"), hit_rate(PANEL), False),
        ],
    ),
    (
        lambda rng, n: draw_rate(rng, n, RARE, 0.70, 0.04),
        [("rare rate", Estimand("m", "y", "q"), RARE, True)],
    ),
    (
        lambda rng, n: draw_high_hits(rng, n, PANEL_HIGH),
        [("hit near 1", Estimand("m", "y", "q"), HIGH_TRUTH, True)],
    ),
]


def logit_interval(value: float, se: float) -> tuple[float, float]:
    """The normal interval taken on the logit scale and mapped back; nan outside (0, 1)."""
    if not 0 < value < 1 or np.isnan(se):
        return float("nan"), float("nan")
    centre = np.log(value / (1 - value))
    half = Z * se / (value * (1 - value))
    return float(special.expit(centre - half)), float(special.expit(centre + half))


def sweep(reps: int, counts: tuple[int, ...] = SWEEP) -> pd.DataFrame:
    """Coverage and mean width per metric x labelled count x row x interval."""
    collected = []
    for index, (draw, metrics) in enumerate(SCENARIOS):
        for n_thin in counts:
            rng = np.random.default_rng(1000 * (index + 1) + n_thin)
            tally: dict[tuple, list] = {}
            for rep in range(reps):
                units = draw(rng, n_thin)
                units["fold"] = dsl.assign_folds(units, seed=rep)
                rows = dsl.estimate(
                    units,
                    [estimand for _, estimand, *_ in metrics],
                    subgroups=("name",),
                )
                by_key = {(r["metric"], r["subgroup"], r["level"]): r for r in rows}
                for name, estimand, truth_by_stratum, _ in metrics:
                    for target, key, truth in (
                        ("all", ("all", "all"), float(SHARES @ truth_by_stratum)),
                        ("own", ("name", str(THIN)), float(truth_by_stratum[THIN])),
                    ):
                        row = by_key[(estimand.name, *key)]
                        intervals = {
                            "normal": (row["dsl_ci_low"], row["dsl_ci_high"]),
                            "logit": logit_interval(row["dsl"], row["dsl_se"]),
                            "human-only": (
                                row["human_only_ci_low"],
                                row["human_only_ci_high"],
                            ),
                        }
                        for method, (low, high) in intervals.items():
                            # An interval that does not exist (nan) covers nothing.
                            tally.setdefault((name, target, method), []).append(
                                (low <= truth <= high, high - low)
                            )
            for (name, target, method), results in tally.items():
                covered, width = np.array(results, dtype=float).T
                collected.append(
                    {
                        "metric": name,
                        "labelled": n_thin,
                        "row": target,
                        "interval": method,
                        "coverage": covered.mean(),
                        "width": np.nanmean(width),
                        "undefined": np.isnan(width).mean(),
                    }
                )
            print(
                f"  simulated {', '.join(m[0] for m in metrics)} at {n_thin}",
                file=sys.stderr,
            )
    return pd.DataFrame(collected)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--reps",
        type=int,
        default=600,
        help="Simulated replications per labelled count and scenario (default 600).",
    )
    args = ap.parse_args()

    results = sweep(args.reps)
    error = float(np.sqrt(0.93 * 0.07 / args.reps))
    print(
        "95% interval coverage, by labelled units in the stratum holding 40% of the "
        f"population\n({args.reps} replications each; Monte Carlo s.e. about {error:.3f}; "
        "'own' is the thin stratum's own row, 'all' the whole population)"
    )
    for name in dict.fromkeys(results["metric"]):
        table = results[results["metric"] == name].pivot(
            index="labelled", columns=["row", "interval"], values="coverage"
        )
        print(f"\n{name}\n{table.round(3).to_string()}")
    own = results[results["row"] == "own"]
    at_cutoff = own[own["labelled"] == MIN_LABELLED]
    print(
        f"\nmean interval width, own row, at {MIN_LABELLED} labelled\n"
        + at_cutoff.pivot(index="metric", columns="interval", values="width")
        .round(3)
        .to_string()
        + "\n\nshare of replications with no logit interval, own row\n"
        + own[own["interval"] == "logit"]
        .pivot(index="labelled", columns="metric", values="undefined")
        .round(3)
        .to_string()
    )

    common = [
        name for _, metrics in SCENARIOS for name, *_, rare in metrics if not rare
    ]
    normal = results[(results["interval"] == "normal") & results["metric"].isin(common)]
    worst = normal.groupby("labelled")["coverage"].min()
    meeting = worst[worst >= CRITERION]
    print(
        f"\nlowest coverage of the normal interval over {', '.join(common)} and both "
        f"rows, by count:\n{worst.round(3).to_string()}\n"
        f"smallest count at {CRITERION} or above: "
        + (str(int(meeting.index.min())) if len(meeting) else "none swept")
    )
    assert worst[MIN_LABELLED] >= CRITERION - 2 * error, (
        f"at MIN_LABELLED = {MIN_LABELLED} the normal interval covers "
        f"{worst[MIN_LABELLED]:.3f}, below {CRITERION} by more than Monte Carlo error"
    )
    print(f"MIN_LABELLED = {MIN_LABELLED} meets the criterion within Monte Carlo error")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
