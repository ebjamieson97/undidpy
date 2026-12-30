###########################################################################################
# first_stage.py: what every silo estimates from its own data                             #
#                                                                                         #
# With covariates, the slopes are estimated from outcomes and covariates in deviations    #
# from their period means (the Frisch-Waugh-Lovell theorem). There are two                #
# implementations:                                                                        #
#   "region"   one set of slopes for all periods. The silo's estimates are its time       #
#              effects lambda_{r,t}, the covariate-adjusted mean outcome of every period  #
#              (Karim, Webb, Austin & Strumpf 2026, eq. 40).                              #
#   "blended"  one set of slopes for every pair of periods that is compared. The silo's   #
#              estimates are the differences between these pairs.                         #
###########################################################################################

from typing import NamedTuple

import numpy as np
from scipy.linalg import solve_triangular

from ._messages import warn

# A covariate is dropped as collinear if the covariates before it explain all of it but this
# share of its norm
COLLINEARITY_RTOL = 1e-7


class PeriodData(NamedTuple):

    # The data of a silo, arranged by period
    rows: list             # the numbers of the observations of every period
    n: np.ndarray          # the numbers of observations
    y_mean: np.ndarray     # the mean of the outcome in every period
    x_mean: np.ndarray     # the means of the covariates
    y_dev: np.ndarray      # the outcome in deviations from the period means
    x_dev: np.ndarray      # the covariates in deviations from the period means


class Orthogonalized(NamedTuple):
    kept: list
    collinear: list
    q: np.ndarray
    r: np.ndarray


class Difference(NamedTuple):
    estimate: float
    variance: float
    collinear: list


def demean_by_period(y, x, period, n_periods):

    # Numbers of observations and means by period, and the variables in deviations from them
    values = np.column_stack([y, x]).astype(float)
    order = np.argsort(period, kind="stable")
    n = np.bincount(period, minlength=n_periods)
    rows = np.split(order, np.cumsum(n)[:-1])
    means = np.full((n_periods, values.shape[1]), np.nan)
    deviations = np.zeros_like(values)
    for t, own in enumerate(rows):
        if len(own) == 0:
            continue
        block = values[own]
        means[t] = block.mean(axis=0)
        block_dev = block - means[t]
        # A variable that is constant within a period has deviations of exactly zero. Rounding could
        # otherwise leave noise that passes for variation.
        block_dev[:, (block == block[0]).all(axis=0)] = 0.0
        deviations[own] = block_dev
    return PeriodData(rows, n, means[:, 0], means[:, 1:], deviations[:, 0], deviations[:, 1:])


def without_covariates(data):
    return data._replace(x_mean=data.x_mean[:, :0], x_dev=data.x_dev[:, :0])


def orthogonalize(x):

    # Decide which covariates to keep, going through the columns of `x` in order, and orthogonalize these. A column of
    # zeros (a covariate that does not vary within periods) is dropped as well, but is not reported as collinear.
    n, p = x.shape
    kept, collinear = [], []
    q = np.zeros((n, p), order="F")
    r = np.zeros((p, p))
    for j in range(p):
        column = x[:, j].copy()
        norm = np.linalg.norm(column)
        if norm == 0:
            continue
        k = len(kept)
        # Twice, which keeps nearly collinear columns accurate
        for _ in range(2):
            coefficients = q[:, :k].T @ column
            column -= q[:, :k] @ coefficients
            r[:k, j] += coefficients
        remainder = np.linalg.norm(column)
        if remainder > COLLINEARITY_RTOL * norm:
            q[:, k] = column / remainder
            r[k, j] = remainder
            kept.append(j)
        else:
            collinear.append(j)
    k = len(kept)
    return Orthogonalized(kept, collinear, q[:, :k], r[:k][:, kept])


def time_effects(data):

    # The time effects lambda_t of the silo ("region"): the coefficients on the period indicators in a regression of the
    # outcome on them and the covariates. Also returns the covariates that were dropped as collinear.
    fit = orthogonalize(data.x_dev)
    effects = data.y_mean
    if fit.kept:
        gamma = solve_triangular(fit.r, fit.q.T @ data.y_dev)
        effects = effects - data.x_mean[:, fit.kept] @ gamma
    return effects, fit.collinear


def two_period_difference(data, pre, post):

    # The difference in the mean outcome between two periods, adjusted for the covariates ("blended"). It is the
    # coefficient on an indicator for `post` in a regression with an intercept and the covariates on the observations of
    # the two periods. Also returns its HC1 variance and the covariates that were dropped as collinear.
    rows = np.concatenate([data.rows[pre], data.rows[post]])
    fit = orthogonalize(data.x_dev[rows])

    # The difference is a sum of a_i y_i over the observations i, which gives its variance
    a = np.repeat([-1 / data.n[pre], 1 / data.n[post]], [data.n[pre], data.n[post]])
    estimate = data.y_mean[post] - data.y_mean[pre]
    resid = data.y_dev[rows]
    if fit.kept:
        x_change = (data.x_mean[post] - data.x_mean[pre])[fit.kept]
        b = solve_triangular(fit.r, x_change, trans="T")
        q_y = fit.q.T @ resid
        a = a - fit.q @ b
        estimate = estimate - b @ q_y
        resid = resid - fit.q @ q_y
    n = len(rows)
    k = 2 + len(fit.kept)
    variance = np.sum(a**2 * resid**2) * n / (n - k) if n > k else np.nan
    return Difference(float(estimate), float(variance), fit.collinear)


def warn_collinear(names, places, implementation):

    # One warning naming the covariates that were dropped as collinear. `places` has one list per covariate, saying in
    # which regressions it was dropped ([""] if there is only one regression).
    texts = []
    for name, where in zip(names, places):
        if where == [""]:
            texts.append(name)
        elif where:
            more = f" and {len(where) - 3} more" if len(where) > 3 else ""
            texts.append(f"{name} ({', '.join(where[:3])}{more})")
    if texts:
        warn(f'Collinear covariates were dropped for implementation "{implementation}": {"; ".join(texts)}. Which of them is '
             "dropped depends on the order in which the covariates are listed, and the estimates can depend on that choice.")
