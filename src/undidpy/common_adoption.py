###########################################################################################
# common_adoption.py: stage three under common adoption                                   #
#                                                                                         #
#   Section 1: The silos' time effects                                                    #
#   Section 2: The regression                                                             #
#   Section 3: All estimates                                                              #
#   Section 4: Jackknife and randomization inference                                      #
#                                                                                         #
# Every silo exports its estimated time effects lambda_{s,t} and the number of            #
# observations behind each of them (in trends_data_{silo_name}.csv). The ATT is beta in   #
# one regression of these estimates on silo effects, time effects and the treatment       #
# indicator D_{s,t} = 1(s is treated, t >= treatment time):                               #
#   lambda_{s,t} = alpha_s + delta_t + beta * D_{s,t} + u_{s,t}                           #
# (Karim, Webb, Austin & Strumpf 2026, Section 5.1, eq. 42), weighted by the number of    #
# observations of each silo and period (eq. 41) unless weights="none".                    #
###########################################################################################

from typing import NamedTuple

import numpy as np

from ._messages import UndidError, join, warn
from .inference import (
    enough_silos_for_jackknife,
    hc_omega,
    jackknife_se_pval,
    label_assignments,
    mean_estimate,
    mean_of_defined,
    ri_pvalue,
    t_pvalue,
    two_silo_se,
)

# beta is not identified if the effects explain all of the treatment indicator but this share
IDENTIFICATION_RTOL = 1e-11

###########################################################################################
# Section 1: The silos' time effects                                                      #
###########################################################################################

class Cells(NamedTuple):

    # One entry per silo and period
    silo: np.ndarray       # the number of the silo in `silos`
    time: np.ndarray       # the number of the period
    y: np.ndarray          # the time effect
    w: np.ndarray          # its weight
    n: np.ndarray          # the number of observations
    post: np.ndarray       # is it a treated period?
    silos: np.ndarray      # the names of the silos
    policy: np.ndarray     # the policy of every silo ("" for control silos)
    var: np.ndarray        # the variance of every silo's difference between two periods

    @property
    def treated(self):
        return self.policy != ""


def select(cells, keep):

    # The cells for which `keep` is True, with the silos and periods numbered again
    silos, silo = np.unique(cells.silo[keep], return_inverse=True)
    _, time = np.unique(cells.time[keep], return_inverse=True)
    return Cells(silo, time, cells.y[keep], cells.w[keep], cells.n[keep], cells.post[keep], cells.silos[silos],
                 cells.policy[silos], cells.var[silos])


def common_adoption_cells(trends, weights, policies):

    # The silos' time effects. `policies` gives the policy of every treated silo. Treated silos are left out if they are not
    # observed both before and after treatment.
    first = trends.drop_duplicates("silo_name")
    silos = first["silo_name"].to_numpy(dtype=object)
    treated = first["treatment_date"].notna().to_numpy()
    if treated.all() or not treated.any():
        raise UndidError(f"Found {(~treated).sum()} untreated silos and {treated.sum()} treated silos. Unable to compute the "
                         "aggregate ATT.")
    number = {name: i for i, name in enumerate(silos)}
    n = trends["n"].to_numpy(dtype=float)
    cells = Cells(np.array([number[name] for name in trends["silo_name"]]), trends["period"].to_numpy(),
                  trends["y"].to_numpy(dtype=float), np.ones(len(n)) if weights == "none" else n, n,
                  (trends["time"] >= first["treatment_date"][treated].iloc[0]).to_numpy(), silos,
                  np.array([policies[name] if is_treated else "" for name, is_treated in zip(silos, treated)], dtype=object),
                  first["var"].to_numpy(dtype=float))

    # Silos without observations in some period have no estimate for it
    empty = np.isnan(cells.y) | ~(cells.w > 0)
    if empty.any():
        labels = [f"{silos[s]} ({time})" for s, time in zip(cells.silo[empty], trends["time_label"][empty])]
        warn(f"No estimate or number of observations for the following silos and periods, which are left out: {join(labels)}")
        if empty.all():
            raise UndidError("Unable to compute the aggregate ATT from the available periods.")
        cells = select(cells, ~empty)
    drop = cells.treated & ~observed_on_both_sides(cells)
    if drop.any():
        warn("The following treated silos are not observed both before and after treatment. They are left out of the analysis: "
             f"{join(cells.silos[drop])}")
        if drop.all():
            raise UndidError("Unable to compute the aggregate ATT from the available periods.")
        cells = select(cells, ~drop[cells.silo])
    if not cells.treated.any():
        raise UndidError("Unable to compute the aggregate ATT from the available periods.")
    return cells


def observed_on_both_sides(cells):

    # Is a silo observed both before and after treatment?
    n_post = np.bincount(cells.silo, cells.post, len(cells.silos))
    return (n_post > 0) & (n_post < np.bincount(cells.silo, minlength=len(cells.silos)))


###########################################################################################
# Section 2: The regression                                                               #
###########################################################################################

class TwoWayEffects:

    # Weighted projection on silo and time effects. The time effects are removed by taking deviations from the weighted mean of
    # each period, which leaves a regression on as many columns as there are silos.
    def __init__(self, cells):
        self.time, self.w = cells.time, cells.w
        self.period_weight = np.bincount(self.time, self.w)
        dummies = (cells.silo[:, None] == np.arange(len(cells.silos))).astype(float)
        columns = self.within_period(dummies)
        # A silo that is alone in all of its periods has no variation left
        size = np.sqrt((columns**2).sum(axis=0))
        columns = columns[:, size > 1e-7 * np.sqrt(self.w @ dummies)]
        u, d, _ = np.linalg.svd(columns, full_matrices=False)
        self.q = u[:, d > 1e-7 * d.max(initial=0)]
        self.leverage = self.w / self.period_weight[self.time] + (self.q**2).sum(axis=1)
        self.n_effects = len(self.period_weight) + self.q.shape[1]

    def within_period(self, v):
        sums = np.zeros((len(self.period_weight), v.shape[1]))
        np.add.at(sums, self.time, self.w[:, None] * v)
        return np.sqrt(self.w)[:, None] * (v - (sums / self.period_weight[:, None])[self.time])

    def residuals(self, v):
        # What the effects leave unexplained of every column, times the square roots of the weights
        v = self.within_period(v)
        return v - self.q @ (self.q.T @ v)


def common_adoption_regression(cells, hc):

    # beta, its standard error and its p-value
    if cells.treated.all() or not cells.treated.any():
        return np.full(3, np.nan)
    effects = TwoWayEffects(cells)
    d = (cells.treated[cells.silo] & cells.post).astype(float)
    d_resid, y_resid = effects.residuals(np.column_stack([d, cells.y])).T
    ss_d = d_resid @ d_resid
    if ss_d <= IDENTIFICATION_RTOL * (cells.w @ d):
        return np.full(3, np.nan)
    beta = d_resid @ y_resid / ss_d

    # The element of the HC sandwich that belongs to beta
    n, k = len(cells.y), effects.n_effects + 1
    if n <= k:
        return np.array([beta, np.nan, np.nan])
    resid = y_resid - beta * d_resid
    h = effects.leverage + d_resid**2 / ss_d
    omega = hc_omega(resid, h, n, k, hc)
    if hc in ("hc2", "hc3", "hc4"):
        omega = np.where(h > 1 - 1e-10, np.nan, omega)  # undefined for an observation of leverage one
    se = np.sqrt(np.sum(d_resid**2 * omega)) / ss_d
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.array([beta, se, t_pvalue(beta / se, n - k)])


###########################################################################################
# Section 3: All estimates                                                                #
###########################################################################################

def common_adoption_compute(cells, by_policy, pool, nperm, hc, ri_kernel_cutoff, rng):

    # The aggregate ATT or, with `by_policy`, the ATT of every policy, from the regression on the silos with that policy and the
    # control silos. `pool` is the weighting of the policies in the pooled ATT (None for none). Returns a dictionary with the
    # estimates as arrays, one row per policy.
    names = sorted(set(cells.policy[cells.treated]))
    policy = np.array([names.index(name) if name != "" else -1 for name in cells.policy])
    rows = []
    for p in range(len(names)):
        own = select(cells, (policy == -1)[cells.silo] | (policy == p)[cells.silo])
        row = common_adoption_regression(own, hc)
        # With two silos and two periods the regression fits perfectly, so the standard error comes from the variances of the
        # two silos' differences
        if len(own.y) == 4 and len(own.silos) == 2 and len(np.unique(cells.time)) == 2 and hc == "hc1" and not np.isnan(row[0]):
            row[1] = two_silo_se(*own.var)
        rows.append(row)
    estimates = np.array(rows)
    att = estimates[:, 0]
    if np.isnan(att).all():
        raise UndidError("Unable to compute the aggregate ATT from the available periods.")

    # The pooled ATT across policies
    products = SiloProducts(cells)
    omega = pooled = None
    if pool is not None:
        omega = np.array([products.policy_weight(policy == p, pool) for p in range(len(names))], dtype=float)
        omega = omega / omega.sum()
        known = ~np.isnan(att)
        pooled = mean_estimate(att[known], omega[known], hc, estimates[known, 1], estimates[known, 2])

    jackknife, pool_jackknife = common_adoption_jackknife(products, policy, att, by_policy, pool)
    placebos, pool_placebos, n_used = common_adoption_ri(cells, products, policy, pool, nperm, rng)
    ri = np.full(len(att), np.nan)
    if placebos is not None:
        ri = np.array([ri_pvalue(placebos[:, p], att[p], ri_kernel_cutoff) for p in range(len(att))])
    if pool is not None:
        pooled = np.array([*pooled, *pool_jackknife(pooled[0]),
                           np.nan if placebos is None else ri_pvalue(pool_placebos, pooled[0], ri_kernel_cutoff)])
    return {"policies": names, "agg": np.column_stack([estimates, jackknife, ri]), "pooled": pooled, "omega": omega, "nperm": n_used}


###########################################################################################
# Section 4: Jackknife and randomization inference                                        #
###########################################################################################

class SiloProducts:

    # What every silo adds to the sums of squares and products behind beta. After taking deviations from the silo means, the
    # regression on time effects and treatment depends on such sums over the silos only, so any set of silos, and any assignment
    # of treatment to them, amounts to adding up these parts. Every silo's part is computed as if the silo were treated.
    def __init__(self, cells):
        n_silos, n_periods = len(cells.silos), cells.time.max() + 1
        z = np.column_stack([cells.time[:, None] == np.arange(n_periods), cells.post, cells.y]).astype(float)
        self.n_periods = n_periods
        self.parts = np.zeros((n_silos, z.shape[1] ** 2))
        for s in range(n_silos):
            own = cells.silo == s
            w = cells.w[own]
            deviations = np.sqrt(w)[:, None] * (z[own] - w @ z[own] / w.sum())
            self.parts[s] = (deviations.T @ deviations).ravel()
        self.weight = np.bincount(cells.silo, cells.w * cells.post, n_silos)
        self.treated_obs = np.bincount(cells.silo, cells.n * cells.post, n_silos)
        self.treated_cells = np.bincount(cells.silo, cells.post, n_silos)

    def policy_weight(self, treated, pool):

        # The weight of a policy in the pooled ATT for one or more sets of treated silos (rows of `treated`)
        if pool == "equal":
            return np.ones(treated.shape[:-1])
        return treated @ {"treated_obs": self.treated_obs, "treated_cells": self.treated_cells,
                          "treated_regions": (self.treated_cells > 0).astype(float)}[pool]

    def betas(self, treated, control):

        # beta for every assignment. The rows of `treated` and `control` say which silos are used as such.
        size, t, d, y = self.n_periods + 2, slice(self.n_periods), self.n_periods, self.n_periods + 1
        used = ((treated | control) @ self.parts).reshape(-1, size, size)
        own = (treated.astype(float) @ self.parts).reshape(-1, size, size)
        # The time effects are collinear, as the silo means are taken out
        inverse = np.linalg.pinv(used[:, t, t], rcond=1e-10, hermitian=True)
        effect_of_d = np.einsum("bij,bj->bi", inverse, own[:, t, d])
        ss_d = own[:, d, d] - np.einsum("bi,bi->b", own[:, t, d], effect_of_d)
        numerator = own[:, d, y] - np.einsum("bi,bi->b", used[:, t, y], effect_of_d)
        identified = treated.any(axis=1) & control.any(axis=1) & (ss_d > IDENTIFICATION_RTOL * (treated @ self.weight))
        return np.divide(numerator, ss_d, out=np.full(len(ss_d), np.nan), where=identified)

    def policy_betas(self, policy, n_policies, pool):

        # The ATT of every policy, and the pooled ATT, for every assignment (row of `policy`: the number of every silo's policy,
        # -1 for control silos and -2 for silos that are left out)
        estimates = np.column_stack([self.betas(policy == p, policy == -1) for p in range(n_policies)])
        if pool is None:
            return estimates, None
        omega = np.column_stack([self.policy_weight(policy == p, pool) for p in range(n_policies)])
        return estimates, mean_of_defined(estimates, omega)


def common_adoption_jackknife(products, policy, att, by_policy, pool):

    # Cluster jackknife: every estimate without each of the silos in turn. Returns the standard error and p-value of every
    # policy, and a function that gives those of the pooled ATT.
    out = np.full((len(att), 2), np.nan)
    if not enough_silos_for_jackknife((policy >= 0).sum(), (policy == -1).sum()):
        return out, lambda att: (np.nan, np.nan)
    without = np.tile(policy, (len(policy), 1))
    np.fill_diagonal(without, -2)
    estimates, pooled = products.policy_betas(without, len(att), pool)
    for p in range(len(att)):
        defined = ~np.isnan(estimates[:, p])
        # The ATT of a policy needs two treated silos and an estimate without any one silo. The aggregate and the pooled ATT use
        # the silos that can be left out.
        if by_policy and ((policy == p).sum() < 2 or not defined.all()):
            continue
        out[p] = jackknife_se_pval(estimates[defined, p], att[p])
    return out, lambda att: jackknife_se_pval(pooled[~np.isnan(pooled)], att)


def common_adoption_ri(cells, products, policy, pool, nperm, rng):

    # Randomization inference: assign treatment (and the policies) to other sets of silos, as many as were actually treated.
    # Returns the estimates of every policy, the pooled ones, and the number of assignments.
    incomplete = ~observed_on_both_sides(cells)
    if incomplete.any():
        warn("Randomization inference is not possible. The following silos do not have estimates both before and after treatment: "
             f"{join(cells.silos[incomplete])}")
        return None, None, np.nan
    n_policies = policy.max() + 1
    g, assigned = label_assignments((policy >= 0).astype(int), policy, nperm, rng)
    if n_policies > 1:
        return *products.policy_betas(assigned, n_policies, pool), len(g)

    # With one policy, every assignment uses all silos. The treatment indicator is the sum over the treated silos of
    # 1(silo, post), so beta for every assignment follows from the residuals of these silo-specific indicators.
    treated = g.astype(float)
    effects = TwoWayEffects(cells)
    silo_post = (cells.silo[:, None] == np.arange(len(cells.silos))) * cells.post[:, None]
    e_resid = effects.residuals(silo_post.astype(float))
    y_resid = effects.residuals(cells.y[:, None])
    ss_d = np.sum(treated @ (e_resid.T @ e_resid) * treated, axis=1)
    identified = ss_d > IDENTIFICATION_RTOL * (treated @ (cells.w @ silo_post))
    estimates = np.divide((treated @ (e_resid.T @ y_resid))[:, 0], ss_d, out=np.full(len(ss_d), np.nan), where=identified)
    return estimates[:, None], estimates, len(g)
