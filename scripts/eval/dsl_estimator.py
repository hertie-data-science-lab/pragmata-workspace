"""Design-based supervised learning (DSL) estimators on a plain units table.

The pure half of `dsl_estimates.py`: nothing here reads a file or knows what pragmata, a
programme or a metric is. It takes one table of units and returns numbers, which is what
lets `tests/eval/check_dsl.py` simulate a population with a known truth and check the
estimator against it.

The method is that of Egami, Hinck, Stewart and Wei, "Using Imperfect Surrogates for
Downstream Inference: Design-based Supervised Learning for Social Science Applications of
Large Language Models" (NeurIPS 2023, arXiv 2306.04746), for a population mean and for a
ratio of two means. In the paper's notation: every unit has surrogate values Q and
covariates X; a sample of units, each drawn with a known probability pi, also has the
gold-standard value Y (here, the human value). Its Algorithm 1, as applied here:

    1. Partition ALL units, labelled or not, into K folds.
    2. For each fold k, fit a model g_k predicting Y from (Q, X) on the labelled units NOT
       in fold k.
    3. For each unit i of fold k form the bias-corrected pseudo-outcome (the paper's Eq. 4)

           g_k(Q_i, X_i)  +  (R_i / pi_i) * (Y_i - g_k(Q_i, X_i))        R_i = 1 if labelled

    4. Solve the moment equation with the pseudo-outcome in place of Y. For a mean that is
       the mean of the pseudo-outcome; for a ratio, the ratio of two such means.

The first term is a prediction of the human value; the second adds back, from the labelled
sample, what that prediction gets wrong on average. The estimate is consistent however poor
the surrogate or the model, provided pi is right. A good surrogate buys a narrower interval
than the labelled sample gives on its own - `ess_gain` says how much.

The variance is the paper's Proposition 1 sandwich: for a mean over n units, the sum of
squared deviations of the pseudo-outcome from the estimate, divided by n squared; for a
ratio, the same with the stacked moment `numerator - estimate x denominator`. Intervals are
the estimate plus or minus the normal quantile times that standard error. There is no
bootstrap.

WHERE THIS DEPARTS FROM THE PAPER, and nowhere else:

    the learner   The paper's experiments fit g with generalised random forests (the R
                  package grf) and K = 5. Here g is an L2-penalised logistic regression
                  where the labelled values are all 0 or 1, and a ridge regression clipped
                  to the range of the labelled values otherwise, both from scikit-learn and
                  both on (Q, one indicator per stratum), with K = 5. The paper's guarantees
                  do not depend on the learner.
    pi            The paper assumes pi is known because the researcher set it. Here nobody
                  set it: it is ASSUMED that labelling was random within a stratum, and pi
                  is taken to be the labelled share of the stratum (or of a finer cell, see
                  `pi_cell`). Everything rests on that assumption; `balance` can contradict
                  it and cannot confirm it.
    the scale     The paper writes its moment equation for a logistic regression. A mean is
                  its intercept-only case; the estimate and its interval are given here on
                  the scale of the mean itself, not of its logit.

    human-only    The paper's gold-standard-only comparator is the labelled units weighted
                  by 1 / pi, and so is this one. Its variance is not the plain sandwich of
                  that weighted mean, which would treat the labelled count of a stratum as
                  the luck of the draw and so charge the labelled sample for the spread
                  BETWEEN strata. With pi the realised share that spread costs only what it
                  costs the whole table, and the variance here says so (`estimate`). Without
                  this `ess_gain` flatters the surrogate wherever strata differ - by a third
                  in one of the simulations of `tests/eval/check_dsl.py`.

The two comparators are the paper's: automated-only is its surrogate-only estimator (the
mean of q, the surrogate's own value of the metric), and human-only its gold-standard-only
estimator.

WHAT IS ESTIMATED. The target is the mean in the population the units were drawn from -
units like these, of which the table is one draw - not the mean of the table's own units.
Standard errors and intervals therefore count the luck of which units are in the table as
well as the luck of which were labelled. Read as statements about the table's own units,
they are conservative: too wide, and more so the larger the labelled share.

WHICH UNITS. A stratum with no labelled unit cannot be corrected, and one with a handful
cannot be corrected with an interval that means anything. Strata with fewer than
`min_labelled` labelled units are therefore left out of all three estimates, and of the
fitting of g, so that the three always describe the same units - the corrected population;
`n_uncorrected` counts the units left out. A row none of whose units are in the corrected
population carries the automated-only estimate alone.

The units table, one row per unit:

    unit_id   unique identifier (it fixes the row order, so results do not depend on it)
    stratum   the group labelling is assumed random within; also the covariate X of g
    r         bool, whether the unit has a human value
    fold      the unit's fold, for every unit - see `assign_folds`
    <y>, <q>  one pair of value columns per estimand; y is read only where r is true
    ...       any further surrogate columns an estimand names in `features`, any subgroup
              columns named in `subgroups`, and the `pi_cell` column if one is given

`pi` is not an input: it is a labelled share, computed from the table.

A REQUIREMENT ON THE FOLDS THAT THIS MODULE CANNOT CHECK. If the surrogate values themselves
come from a model trained on the human values - a fine-tuned evaluator - then every unit's
surrogate value, labelled or not, must come from a model that did not see the labelled
units of that unit's fold, and `fold` here must be that same partition. Otherwise g is
fitted to surrogate values that already encode the labels it is fitted against.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

# The subgroup and level written on the whole-population row.
OVERALL = "all"

# Folds of the cross-fit, as in the paper's experiments.
N_FOLDS = 5
# Penalties of the two learners: scikit-learn's defaults. Mild at a few hundred labelled
# units, and enough that a stratum with a handful of them in a training fold, or a
# surrogate that separates them perfectly, cannot send a coefficient to infinity.
LOGISTIC_C = 1.0
RIDGE_ALPHA = 1.0
# A standard error at or below this is zero but for rounding: the values behind it are all
# alike. The quantities estimated are of order one, so nothing measured is this small.
NO_SPREAD = 1e-12

STATUS_OK = "ok"
# Some of the (sub)population sits in strata outside the corrected population. Those units
# are in none of the row's three estimates, which describe the rest - `n_uncorrected` counts
# them.
STATUS_PARTLY_UNCORRECTED = "partly_uncorrected"
# The row has no labelled unit to correct with: the automated-only estimate stands alone,
# and there is no human-only or DSL estimate.
STATUS_UNCORRECTED = "uncorrected_no_labels"
# The row has labelled units, but all of it sits in strata with fewer than `min_labelled`:
# again the automated-only estimate alone. Withholding the other two is the point.
STATUS_BELOW_MIN = "below_min_labelled"
# A ratio whose corrected denominator is not positive.
STATUS_NO_DENOMINATOR = "undefined_no_denominator"

BALANCE_OK = "ok"
BALANCE_TOO_FEW = "too_few_units"
BALANCE_ZERO_VARIANCE = "zero_variance"


@dataclass(frozen=True)
class Estimand:
    """One quantity to estimate, by the units-table columns it reads.

    A mean of `y`, or - when the two `*_den` columns are named - the ratio of the mean of `y`
    to the mean of `y_den`, each corrected separately. A conditional rate is that ratio: its
    numerator column is 1 where the condition and the event both hold, its denominator
    column 1 where the condition holds.

    `q` is the surrogate's own value of what `y` measures: the automated-only estimate is
    its mean, and it is the first predictor of g. `features` names further surrogate columns
    for g to predict from - a predicted probability, say - used for the numerator and the
    denominator alike.
    """

    name: str
    y: str
    q: str
    y_den: str | None = None
    q_den: str | None = None
    features: tuple[str, ...] = ()


def _sorted(units: pd.DataFrame) -> pd.DataFrame:
    """The table in unit_id order, so that nothing depends on the order it arrived in."""
    if units["unit_id"].duplicated().any():
        raise ValueError("unit_id must be unique in the units table")
    return units.sort_values("unit_id", kind="stable").reset_index(drop=True)


def strata_table(units: pd.DataFrame) -> list[dict]:
    """Per stratum: population count, labelled count, and pi, the labelled share."""
    counts = (
        units.assign(r=units["r"].astype(bool))
        .groupby("stratum", sort=True)["r"]
        .agg(["size", "sum"])
    )
    return [
        {
            "stratum": name,
            "n_population": int(size),
            "n_labelled": int(n),
            "pi": float(n / size),
        }
        for name, size, n in counts.itertuples()
    ]


def assign_folds(
    units: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = 0
) -> pd.Series:
    """A fold for every unit, labelled or not: a seeded random partition into `n_folds`.

    Dealt out separately within each stratum's labelled and unlabelled units, so that every
    fold holds its share of each stratum's labels and no model is fitted without a stratum
    it is then asked to predict. Returned on the index of `units`.
    """
    rng = np.random.default_rng(seed)
    frame = units.assign(r=units["r"].astype(bool)).sort_values(
        "unit_id", kind="stable"
    )
    fold = pd.Series(0, index=frame.index, dtype="int64")
    for _, block in frame.groupby(["stratum", "r"], sort=True):
        dealt = (rng.permutation(len(block)) + rng.integers(n_folds)) % n_folds
        fold.loc[block.index] = dealt
    return fold.reindex(units.index)


def _predict(
    train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, binary: bool
) -> np.ndarray:
    """g fitted on the training units and applied to the test units."""
    if len(train_y) == 0:
        raise ValueError(
            "a fold holds every labelled unit of the corrected population: there is "
            "nothing outside it to fit g on"
        )
    low, high = train_y.min(), train_y.max()
    if low == high:
        # One value among the labels: that value is the prediction, and no model is fitted.
        return np.full(len(test_x), low)
    if binary:
        model = LogisticRegression(C=LOGISTIC_C, max_iter=1000).fit(train_x, train_y)
        return model.predict_proba(test_x)[:, 1]
    return np.clip(
        Ridge(alpha=RIDGE_ALPHA).fit(train_x, train_y).predict(test_x), low, high
    )


def _ratio_of_sums(
    numerator: np.ndarray, denominator: np.ndarray
) -> tuple[float, float]:
    """(estimate, standard error) of sum(numerator) / sum(denominator) over the given units.

    The solution of the moment equation sum(numerator - estimate x denominator) = 0 and its
    sandwich standard error, sqrt(sum((numerator - estimate x denominator)^2)) /
    sum(denominator). With a denominator of ones that is a mean and the paper's variance for
    it. Both nan where the denominator's sum is not positive; the standard error nan, too,
    where it comes out as zero but for rounding - values that are all alike are nothing to
    estimate a variance from, and an interval of zero width would claim otherwise.
    """
    total = denominator.sum()
    if not total > 0:
        return float("nan"), float("nan")
    value = numerator.sum() / total
    se = math.sqrt(((numerator - value * denominator) ** 2).sum()) / total
    return float(value), se if se > NO_SPREAD else float("nan")


def estimate(
    units: pd.DataFrame,
    estimands: list[Estimand],
    *,
    subgroups: tuple[str, ...] = (),
    min_labelled: int = 1,
    pi_cell: str | None = None,
    ci_level: float = 0.95,
) -> list[dict]:
    """Human-only, automated-only and DSL estimates per estimand, overall and per subgroup.

    One row per estimand x (subgroup, level), the whole population first as
    (`all`, `all`). A row is computed on the units of its subgroup that sit in a stratum
    with at least `min_labelled` labelled units (and at least one, whatever is asked);
    `n_population` counts them and `n_uncorrected` the rest. Where there are none, the row
    is the automated-only estimate over all the subgroup's units.

    pi is the labelled share of the unit's stratum - or, with `pi_cell` naming a column, of
    the units of its stratum that share its value in that column. Every such cell of a
    corrected stratum must hold a labelled unit: a cell with none has pi = 0, which the
    method does not allow, and is refused rather than patched.

    A subgroup's rows are the moment equation solved on its units: the mean of their
    pseudo-outcomes, with the pi and the g of the whole table.

    Standard errors are the sandwich ones (see the module docstring) and intervals normal.
    The human-only one is taken cell by cell of pi: with u = y - estimate (times the
    denominator's value, for a ratio) on the row's labelled units and 0 on the cell's other
    labelled units, a cell of N units, n of them labelled, adds

        N * mean(u)^2  +  (N / n)^2 * sum((u - mean(u))^2)

    to the variance of the weighted sum - what the cell's level costs at the size of the
    cell, and what its labelled units' scatter costs at the size of the sample.

    Standard errors of the human-only and DSL estimates are nan on a row with fewer than two
    labelled units, which is no sample to estimate a variance from. `ess_gain` is the human-only
    variance over the DSL variance - how many times larger a labelled sample would have to
    be to match DSL without the surrogate - and nan unless both standard errors exist.
    """
    frame = _sorted(units)
    n_units = len(frame)
    r = frame["r"].to_numpy(dtype=bool)
    fold = frame["fold"].to_numpy()
    if pd.isna(fold).any():
        raise ValueError("every unit needs a fold, labelled or not")
    codes, _ = pd.factorize(frame["stratum"], sort=True)
    labelled_per_stratum = np.bincount(codes, weights=r)
    corrected = labelled_per_stratum[codes] >= max(min_labelled, 1)

    cells = codes
    if pi_cell is not None:
        cells, _ = pd.factorize(
            pd.MultiIndex.from_arrays([codes, frame[pi_cell].to_numpy()])
        )
    cell_size = np.bincount(cells)
    cell_labelled = np.bincount(cells, weights=r)
    if (cell_labelled[cells[corrected]] == 0).any():
        raise ValueError(
            f"a {pi_cell} cell of a corrected stratum has no labelled unit, so its pi is 0"
        )
    with np.errstate(divide="ignore"):
        weights = np.where(r & corrected, cell_size[cells] / cell_labelled[cells], 0.0)

    sampled = cell_labelled > 0

    kept = np.unique(codes[corrected])
    indicators = (codes[:, None] == kept[None, :]).astype(float)
    folds = np.unique(fold[corrected])

    def column(name: str) -> np.ndarray:
        values = frame[name].to_numpy(dtype=float)
        if np.isnan(values).any():
            raise ValueError(f"{name} must be present for every unit")
        return values

    def parts_of(y_column: str, q_column: str, features: tuple[str, ...]) -> dict:
        """The per-unit numerators of the three estimates of one mean."""
        q = column(q_column)
        # y is read only where r is true; elsewhere it is multiplied by a zero weight, and
        # zero rather than nan is what keeps that product zero.
        y = np.where(r, frame[y_column].to_numpy(dtype=float), 0.0)
        if np.isnan(y).any():
            raise ValueError(f"{y_column} must be present for every labelled unit")
        design = np.column_stack([q, *(column(name) for name in features), indicators])
        binary = bool(np.isin(y[r & corrected], (0.0, 1.0)).all())
        g = np.zeros(n_units)
        for k in folds:
            test = corrected & (fold == k)
            train = corrected & r & (fold != k)
            g[test] = _predict(design[train], y[train], design[test], binary)
        return {
            "automated": q,
            "human": weights * y,
            "dsl": g + weights * (y - g),
            "y": y,
        }

    def human_se(score: np.ndarray, total: float) -> float:
        """Standard error of the weighted sum of `score` over the labelled units, / total."""
        mean = np.bincount(cells, weights=score, minlength=len(cell_size))[sampled]
        mean /= cell_labelled[sampled]
        scatter = np.bincount(cells, weights=score**2, minlength=len(cell_size))[
            sampled
        ]
        scatter -= cell_labelled[sampled] * mean**2
        scale = cell_size[sampled] / cell_labelled[sampled]
        variance = (cell_size[sampled] * mean**2 + scale**2 * scatter).sum()
        se = math.sqrt(max(variance, 0.0)) / total
        return se if se > NO_SPREAD else float("nan")

    groups = [(OVERALL, OVERALL, np.ones(n_units, dtype=bool))]
    for name in subgroups:
        values = frame[name].astype(str).to_numpy()
        groups += [(name, level, values == level) for level in sorted(set(values))]

    ones = np.ones(n_units)
    z = NormalDist().inv_cdf(0.5 + ci_level / 2)
    rows = []
    for estimand in estimands:
        numerator = parts_of(estimand.y, estimand.q, estimand.features)
        if estimand.y_den is None:
            denominator = {"automated": ones, "human": weights, "dsl": ones, "y": ones}
        else:
            denominator = parts_of(estimand.y_den, estimand.q_den, estimand.features)

        for subgroup, level, member in groups:
            # The units the row is computed on: the group's corrected units, or failing any,
            # all of the group - on which only the automated-only estimate exists.
            in_population = member & corrected
            basis = in_population if in_population.any() else member
            n_labelled = int((basis & r).sum())
            n_uncorrected = int((member & ~corrected).sum())

            row = {
                "metric": estimand.name,
                "subgroup": subgroup,
                "level": level,
                "n_population": int(basis.sum()),
                "n_labelled": n_labelled,
                "n_uncorrected": n_uncorrected,
            }
            for name, column_name in (
                ("human", "human_only"),
                ("automated", "automated_only"),
                ("dsl", "dsl"),
            ):
                value = se = float("nan")
                if name == "automated" or (n_labelled and in_population.any()):
                    value, se = _ratio_of_sums(
                        numerator[name][basis], denominator[name][basis]
                    )
                if name == "human" and not math.isnan(value):
                    score = np.where(
                        basis & r, numerator["y"] - value * denominator["y"], 0.0
                    )
                    se = human_se(score, denominator["human"][basis].sum())
                if name != "automated" and n_labelled < 2:
                    se = float("nan")
                row[column_name] = value
                row[f"{column_name}_se"] = se
                row[f"{column_name}_ci_low"] = value - z * se
                row[f"{column_name}_ci_high"] = value + z * se
            row["ess_gain"] = (row["human_only_se"] / row["dsl_se"]) ** 2

            if n_labelled == 0:
                row["status"] = STATUS_UNCORRECTED
            elif not in_population.any():
                row["status"] = STATUS_BELOW_MIN
            elif math.isnan(row["dsl"]):
                row["status"] = STATUS_NO_DENOMINATOR
            elif n_uncorrected:
                row["status"] = STATUS_PARTLY_UNCORRECTED
            else:
                row["status"] = STATUS_OK
            rows.append(row)
    return rows


def _two_sided_p(gap: float, variance: float) -> float:
    """Two-sided normal p-value of a difference with the given variance under the null."""
    if not variance > 0:
        return float("nan")
    return float(math.erfc(abs(gap) / math.sqrt(2 * variance)))


def balance(units: pd.DataFrame, columns: list[str]) -> list[dict]:
    """Labelled against unlabelled units, one row per stratum x column and one pooled row.

    A check on the assumption everything above rests on - that labelling was random within
    strata. If it was, the labelled and unlabelled units of a stratum differ on any
    pre-labelling quantity only by chance, and how much chance allows is known: the
    difference in means has variance S^2 (1/n_labelled + 1/n_unlabelled), S^2 being the
    column's variance over the whole stratum. Each row carries

        smd       (mean labelled - mean unlabelled) / sqrt((var labelled + var unlabelled) / 2)
        smd_se    the standard error of `smd` under random labelling - with few labelled
                  units it is large, and an `smd` well inside it says nothing either way
        p_value   two-sided, normal approximation, for the difference against that variance

    `smd` needs two units on each side, and is undefined where neither side varies but the
    means differ. Missing values in a column are left out of that column's rows.

    The pooled row (`stratum` = `all`) combines the strata's differences with weights
    n_labelled * n_unlabelled / N, the weights that give the most precise combination, and
    standardises by the within-stratum spread; its two means are the strata's means under
    those weights. It is the row with the power to show a lean the single strata cannot. A
    test that finds nothing is no proof of random labelling: it speaks only for the columns
    given, and only as loudly as the labelled counts allow.
    """
    rows = []
    pooled = {column: [] for column in columns}
    for stratum, block in _sorted(units).groupby("stratum", sort=True):
        labelled_rows = block["r"].to_numpy(dtype=bool)
        for column in columns:
            values = block[column].to_numpy(dtype=float)
            present = ~np.isnan(values)
            labelled = values[labelled_rows & present]
            unlabelled = values[~labelled_rows & present]
            row = {
                "stratum": stratum,
                "variable": column,
                "n_labelled": len(labelled),
                "n_unlabelled": len(unlabelled),
                "mean_labelled": labelled.mean() if len(labelled) else float("nan"),
                "mean_unlabelled": (
                    unlabelled.mean() if len(unlabelled) else float("nan")
                ),
                "smd": float("nan"),
                "smd_se": float("nan"),
                "p_value": float("nan"),
                "status": BALANCE_OK,
            }
            rows.append(row)
            if len(labelled) and len(unlabelled):
                weight = len(labelled) * len(unlabelled) / present.sum()
                pooled[column].append((row, weight, values[present].var(ddof=1)))
            if len(labelled) < 2 or len(unlabelled) < 2:
                row["status"] = BALANCE_TOO_FEW
                continue
            gap = row["mean_labelled"] - row["mean_unlabelled"]
            spread = np.sqrt((labelled.var(ddof=1) + unlabelled.var(ddof=1)) / 2)
            variance = values[present].var(ddof=1) / weight
            if spread > 0:
                row["smd"] = float(gap / spread)
                row["smd_se"] = float(np.sqrt(variance) / spread)
                row["p_value"] = _two_sided_p(gap, variance)
            elif gap == 0:
                row["smd"] = 0.0
            else:
                row["status"] = BALANCE_ZERO_VARIANCE

    for column, parts in pooled.items():
        row = {
            "stratum": OVERALL,
            "variable": column,
            "n_labelled": sum(part["n_labelled"] for part, _, _ in parts),
            "n_unlabelled": sum(part["n_unlabelled"] for part, _, _ in parts),
            "mean_labelled": float("nan"),
            "mean_unlabelled": float("nan"),
            "smd": float("nan"),
            "smd_se": float("nan"),
            "p_value": float("nan"),
            "status": BALANCE_OK,
        }
        rows.append(row)
        if not parts:
            row["status"] = BALANCE_TOO_FEW
            continue
        weights = np.array([weight for _, weight, _ in parts])
        variances = np.array([variance for _, _, variance in parts])
        sizes = np.array(
            [part["n_labelled"] + part["n_unlabelled"] for part, _, _ in parts]
        )
        for side in ("mean_labelled", "mean_unlabelled"):
            row[side] = float(
                weights @ [part[side] for part, _, _ in parts] / weights.sum()
            )
        gap = row["mean_labelled"] - row["mean_unlabelled"]
        variance = float(weights @ variances / weights.sum() ** 2)
        spread = np.sqrt((sizes - 1) @ variances / (sizes - 1).sum())
        if spread > 0:
            row["smd"] = float(gap / spread)
            row["smd_se"] = float(np.sqrt(variance) / spread)
            row["p_value"] = _two_sided_p(gap, variance)
        else:
            row["smd"] = 0.0
    return rows
