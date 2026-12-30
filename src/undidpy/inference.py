###########################################################################################
# inference.py: standard errors and p-values for common and for staggered adoption        #
#                                                                                         #
#   Section 1: Means of estimates and their standard errors                               #
#   Section 2: Jackknife                                                                  #
#   Section 3: Randomization inference p-values                                           #
#   Section 4: Other assignments of the treatment times                                   #
#                                                                                         #
# The jackknife and the randomization inference recompute every estimate many times: once #
# without each silo, and once for every other assignment of the treatment times to the    #
# silos. The silos' own estimates do not depend on the assignment, so all of these are    #
# computed at once with matrix products instead of one at a time.                         #
###########################################################################################

import numpy as np
from scipy.special import ndtr, stdtr

from ._messages import warn

# Estimates that differ by less than this share are equal up to rounding error
RTOL = np.sqrt(np.finfo(float).eps)

###########################################################################################
# Section 1: Means of estimates and their standard errors                                 #
###########################################################################################

def t_pvalue(statistic, df):

    # Two-sided p-value of a t statistic. Without degrees of freedom there is none.
    df = np.where(np.asarray(df) > 0, df, np.nan)
    return 2 * stdtr(df, -np.abs(statistic))


def hc_omega(resid, h, n, k, hc):

    # The squared residuals with the adjustment of the HC estimator: for the numbers of observations n and of coefficients k
    # (HC1) or for the leverages h (HC2, HC3 and HC4)
    if hc == "hc0":
        return resid**2
    with np.errstate(divide="ignore", invalid="ignore"):
        if hc == "hc1":
            return resid**2 * (np.float64(n) / (n - k))
        power = {"hc2": 1, "hc3": 2, "hc4": np.minimum(4, h / np.mean(h))}[hc]
        return resid**2 / (1 - h) ** power


def mean_estimate(x, w, hc, se=(np.nan,), pval=(np.nan,)):

    # The weighted mean of estimates, with the standard error and p-value from a regression of them on a constant. The mean of
    # a single estimate keeps the estimate's own standard error and p-value.
    n = len(x)
    if n == 1:
        return np.array([x[0], se[0], pval[0]], dtype=float)
    w = w / np.sum(w)
    att = np.sum(w * x)
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.sqrt(np.sum(w**2 * hc_omega(x - att, w, n, 1, hc)))
        return np.array([att, se, t_pvalue(att / se, n - 1)])


def two_silo_se(var_1, var_2):

    # The standard error of the difference between two silos' estimates from their variances. A variance of zero is not a
    # sensible estimate, so it gives NaN.
    var_1, var_2 = np.asarray(var_1, dtype=float), np.asarray(var_2, dtype=float)
    positive = np.minimum(var_1, var_2) > 1e-20 * np.maximum(var_1, var_2)
    return np.sqrt(np.where(positive, var_1 + var_2, np.nan))


def mean_of_defined(values, weights):

    # Row by row, the weighted mean of the values that are defined (not NaN)
    defined = ~np.isnan(values)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(defined, weights * np.where(defined, values, 0), 0).sum(axis=1) / np.where(defined, weights, 0).sum(axis=1)


###########################################################################################
# Section 2: Jackknife                                                                    #
###########################################################################################

def jackknife_se_pval(estimates, att):

    # Cluster jackknife standard error and p-value from the estimates without each of the silos, centered at their mean
    # (Karim, Webb, Austin & Strumpf 2026, eq. 10). The p-value is that of the full-sample estimate `att`, from a
    # t distribution with n - 1 degrees of freedom.
    n = len(estimates)
    if n < 2:
        return np.nan, np.nan
    se = np.sqrt(np.sum((estimates - np.mean(estimates)) ** 2) * ((n - 1) / n))
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(se), float(t_pvalue(att / se, n - 1))


def enough_silos_for_jackknife(n_treated, n_control):
    enough = n_treated >= 2 and n_control >= 2
    if not enough:
        warn("At least 2 treated silos and 2 control silos are needed for the jackknife.")
    return enough


###########################################################################################
# Section 3: Randomization inference p-values                                             #
###########################################################################################

def ri_pvalue(placebos, att, ri_kernel_cutoff):

    # The p-value of the estimate `att`, given the estimates under other assignments. It is kernel-smoothed if fewer than
    # `ri_kernel_cutoff` assignments were used.
    smooth = 2 <= len(placebos) < ri_kernel_cutoff
    placebos = placebos[np.isfinite(placebos)]
    n = len(placebos)
    if n == 0 or not np.isfinite(att):
        return np.nan
    att = abs(att)
    size = np.abs(placebos)

    # Racine and MacKinnon (2007): smooths the indicator |placebo| >= |att|, as few assignments give only a few possible
    # p-values. It needs estimates that vary.
    if smooth and n >= 2 and np.std(placebos, ddof=1) > RTOL * size.max():
        h = 1.575 * np.std(placebos, ddof=1) * n ** (-4 / 9)
        return float(1 - np.mean(ndtr((att - size) / h)))

    # MacKinnon and Webb (2020). Ties count as at least as large.
    tolerance = RTOL * max(att, size.max())
    return float((1 + np.sum(size >= att - tolerance)) / (1 + n))


###########################################################################################
# Section 4: Other assignments of the treatment times                                     #
#                                                                                         #
# Assignments are the arrangements of a multiset of labels 0, 1, ... They are numbered in #
# lexicographic order, so different numbers give different assignments.                   #
###########################################################################################

# Whole numbers up to this one are exact in double precision
EXACT = 2.0**53


def uniforms(rng, rows, columns):

    # Uniform random numbers (a function of its own so that tests can replace them)
    return rng.random((rows, columns))


def label_assignments(g, policy, nperm, rng):

    # Draw other assignments of the treatment times and policies to the silos. A silo's treatment time and policy move
    # together. `g` is the period from which each silo is treated (-1 for never) and `policy` the number of its policy (-1 for
    # control silos). Returns both as matrices, with one row per assignment. The rows are all different, and none is the actual
    # assignment. If there are at most `nperm` other assignments, all of them are returned.
    labels, observed = np.unique(np.column_stack([g, policy]), axis=0, return_inverse=True)
    observed = observed.reshape(-1)
    counts = np.bincount(observed)
    n_other = n_arrangements(counts) - 1
    if nperm > n_other:
        warn(f"'nperm' was set to {nperm} but only {n_other:.0f} exist. Setting nperm to {n_other:.0f}.")
        nperm = int(n_other)
    if nperm < 399:
        warn("'nperm' is less than 399.")
    if np.isfinite(n_other):
        ranks = np.arange(nperm) if nperm == n_other else rng.choice(int(n_other), nperm, replace=False)
        # Skip the number of the actual assignment
        ranks = ranks + (ranks >= rank_arrangement(observed, counts))
        drawn = unrank_arrangements(ranks, counts)
    else:
        drawn = shuffle_arrangements(observed, nperm, rng)
    return labels[drawn, 0], labels[drawn, 1]


def n_arrangements(counts):

    # The number of arrangements, or infinity if it is too large for exact arithmetic in double precision
    total, position = 1.0, 0
    for count in counts:
        for i in range(1, count + 1):
            position += 1
            if total * position > EXACT:
                return np.inf
            total = total * position / i
    return np.inf if total * position > EXACT else total


def unrank_arrangements(ranks, counts):

    # The arrangements with these numbers, one per row. Of the arrangements of what is left, the share counts[j] / sum(counts)
    # starts with label j, so blocks of that size are skipped until the number falls inside one (Knuth, The Art of Computer
    # Programming, Vol. 4A, Section 7.2.1.2).
    k = ranks.astype(float)
    n, size = len(k), int(np.sum(counts))
    left = np.tile(np.asarray(counts, dtype=float), (n, 1))
    total = np.full(n, n_arrangements(counts))
    arrangements = np.zeros((n, size), dtype=int)
    for position in range(size):
        undecided = np.ones(n, dtype=bool)
        new_total = total.copy()
        for j in range(len(counts)):
            block = total * left[:, j] / (size - position)
            here = undecided & (k < block)
            arrangements[here, position] = j
            left[here, j] -= 1
            new_total[here] = block[here]
            undecided &= ~here
            k[undecided] -= block[undecided]
        total = new_total
    return arrangements


def rank_arrangement(arrangement, counts):

    # The number of an arrangement in the order of unrank_arrangements()
    counts = np.array(counts, dtype=float)
    remaining = counts.sum()
    total = n_arrangements(counts.astype(int))
    rank = 0.0
    for j in arrangement:
        rank += total * counts[:j].sum() / remaining
        total = total * counts[j] / remaining
        counts[j] -= 1
        remaining -= 1
    return int(round(rank))


def shuffle_arrangements(observed, n, rng):

    # Draw `n` different arrangements by shuffling, for the case of too many arrangements to number them
    seen = {observed.tobytes()}
    drawn = []
    while len(drawn) < n:
        arrangement = rng.permutation(observed)
        key = arrangement.tobytes()
        if key not in seen:
            seen.add(key)
            drawn.append(arrangement)
    return np.array(drawn)
