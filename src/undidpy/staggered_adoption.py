###########################################################################################
# staggered_adoption.py: stage three under staggered adoption                             #
#                                                                                         #
#   Section 1: Aggregations                                                               #
#   Section 2: Differences                                                                #
#   Section 3: ATT(r,t), subaggregate ATTs and the aggregate ATT                          #
#   Section 4: The estimates for any assignment of the treatment times                    #
#   Section 5: Jackknife                                                                  #
#   Section 6: Randomization inference                                                    #
#                                                                                         #
# 1. Differences. For every treatment time g and period t >= g, each silo has the change  #
#    in its outcome between t and g - 1, the period before g. They come from the filled   #
#    diff_df CSV files ("blended") or are differences of the time effects in the trends   #
#    data CSV files ("region"). A pair (g, t) is called a cell below.                     #
# 2. ATT(r,t), the effect on treated silo r in period t, is its difference minus the      #
#    (weighted) mean of the differences of its control silos (Karim, Webb, Austin &       #
#    Strumpf 2026, eq. 45; Karim & Webb 2026, eq. 48).                                    #
# 3. Every subaggregate ATT is a weighted mean of ATT(r,t)'s, and the aggregate ATT a     #
#    weighted mean of subaggregate ATTs (Karim, Webb, Austin & Strumpf 2026, eq. 46;      #
#    Karim & Webb 2026, eq. 49).                                                          #
#                                                                                         #
# Periods are numbered from 0, and -1 stands for never treated.                           #
###########################################################################################

import re
from typing import NamedTuple

import numpy as np
import pandas as pd

from ._messages import UndidError, join, warn
from .inference import (
    enough_silos_for_jackknife,
    jackknife_se_pval,
    label_assignments,
    mean_estimate,
    mean_of_defined,
    ri_pvalue,
    t_pvalue,
    two_silo_se,
    uniforms,
)

###########################################################################################
# Section 1: Aggregations                                                                 #
###########################################################################################

# What each aggregation averages over: the columns of the ATT(r,t) table that define its groups, and what the groups are called
AGGREGATIONS = {
    "cohort": (["g"], "Treatment Time"),
    "region": (["silo"], "Silo"),
    "simple": (["g", "t"], "Treatment Time;Period"),
    "rgt": (["silo", "g", "t"], "Silo: Treatment Time;Period"),
    "time": (["event_time"], "Periods Post Treatment"),
    "calendar": (["t"], "Period"),
    "policy": ([], "Policy"),
    "policy_gt": (["g", "t"], "Policy: Treatment Time;Period"),
    "policy_cohort": (["g"], "Policy: Treatment Time"),
    "policy_calendar": (["t"], "Policy: Period"),
    "policy_time": (["event_time"], "Policy: Periods Post Treatment"),
}


def is_policy_agg(agg):
    return agg.startswith("policy")


###########################################################################################
# Section 2: Differences                                                                  #
#                                                                                         #
# A table with one row per silo and cell. `treat` is 1 for treated silos in the cells of  #
# their own treatment time, 0 for never-treated silos, and -1 for treated silos in the    #
# cells of other treatment times.                                                         #
###########################################################################################

def blended_differences(diff_df, covariates):

    # The differences in the filled diff_df CSV files ("blended"), and the dates of the periods
    diff_df = diff_df.sort_values(["g", "t"], kind="stable")
    g, t = (diff_df[name].to_numpy().astype("datetime64[D]") for name in ("g", "t"))
    dates = np.unique(np.concatenate([g, t]))
    differences = pd.DataFrame({"silo": diff_df["silo_name"].to_numpy(dtype=object), "g": np.searchsorted(dates, g),
                                "t": np.searchsorted(dates, t), "treat": diff_df["treat"].to_numpy()})
    # t is the first, second, ... period from g on
    differences["event_time"] = differences.groupby("g")["t"].rank(method="dense").astype(int) - 1
    suffix = "_covariates" if covariates else ""
    for name, column in (("diff", "diff_estimate" + suffix), ("var", "diff_var" + suffix), ("n", "n"), ("n_t", "n_t")):
        differences[name] = diff_df[column].to_numpy(dtype=float)
    return differences, dates


def region_differences(trends):

    # The same differences from the time effects in the trends data ("region")
    silos = list(dict.fromkeys(trends["silo_name"]))
    dates = np.unique(trends["time"].to_numpy().astype("datetime64[D]"))
    position = trends["silo_name"].map({name: i for i, name in enumerate(silos)}).to_numpy(), trends["period"].to_numpy()
    effects, n = (np.full((len(silos), len(dates)), np.nan) for _ in range(2))
    effects[position] = trends["y"]
    n[position] = trends["n"]
    first = (trends["period"] - trends["time_since_treatment"]).fillna(-1).astype(int).to_numpy()
    own = np.full(len(silos), -1)
    own[position[0]] = first

    cells = np.array([(g, t) for g in np.unique(own[own >= 0]) for t in range(g, len(dates))])
    s = np.repeat(np.arange(len(silos)), len(cells))
    g, t = np.tile(cells, (len(silos), 1)).T
    return pd.DataFrame({
        "silo": np.array(silos, dtype=object)[s], "g": g, "t": t,
        "treat": np.where(own[s] == -1, 0, np.where(own[s] == g, 1, -1)), "event_time": t - g,
        "diff": effects[s, t] - effects[s, g - 1], "var": np.nan, "n": n[s, t] + n[s, g - 1], "n_t": n[s, t]}), dates


class Prepared(NamedTuple):
    differences: pd.DataFrame
    silos: np.ndarray      # the names of the silos
    own_g: np.ndarray      # the period from which each silo is treated
    incomplete: list       # silos that are missing differences needed for randomization inference
    dates: np.ndarray      # the dates of the periods


def prepare_differences(differences, dates, notyet, needed, date_labels):

    # Select the differences that enter the estimates, for which the columns `needed` must not be missing
    is_treated = differences["treat"] == 1
    if not is_treated.any():
        raise UndidError("No treated silos found. Unable to compute any ATTs.")
    treated_rows = differences[is_treated]
    silos = differences["silo"].unique()
    g_of = dict(zip(treated_rows["silo"], treated_rows["g"]))
    own_g = np.array([g_of.get(name, -1) for name in silos])

    # With `notyet`, silos treated later are controls until their treatment
    if notyet:
        later = differences["silo"].map(g_of).fillna(-1) > differences["t"]
        differences.loc[(differences["treat"] == -1) & later, "treat"] = 0

    available = differences[needed].notna().all(axis=1)
    if not available.all():
        missing = differences[~available]
        labels = [f"{silo} ({date_labels[g]};{date_labels[t]})" for silo, g, t in zip(missing["silo"], missing["g"], missing["t"])]
        more = f", and {len(labels) - 5} more" if len(labels) > 5 else ""
        warn(f"No difference is available for {len(labels)} of the {len(differences)} combinations of silo and (treatment "
             f"time;period): {join(labels[:5])}{more}. These are left out.")
        differences = differences[available]

    # A cell needs both a treated and a control silo
    cell = pd.MultiIndex.from_frame(differences[["g", "t"]])
    complete = cell[differences["treat"] == 1].intersection(cell[differences["treat"] == 0]).unique()
    if len(complete) == 0:
        raise UndidError("No treated silo has a difference for the same treatment time and period as a control silo. Unable to "
                         "compute any ATTs.")
    differences = differences[cell.isin(complete)]

    # Treated silos that enter no estimate, as treated or as control silo
    used = np.isin(silos, differences["silo"][differences["treat"] != -1].to_numpy(dtype=object))
    unused = silos[(own_g >= 0) & ~used]
    if len(unused) > 0:
        warn(f"No ATT can be computed for the following treated silos. They are left out of the analysis: {join(unused)}")
        differences = differences[~differences["silo"].isin(unused)]
    n_rows = differences["silo"].value_counts()
    keep = np.array([name in n_rows.index for name in silos])
    silos, own_g = silos[keep], own_g[keep]

    # Randomization inference gives every silo every treatment time, so it needs the difference of every silo in every cell.
    # Every treated silo also needs to be observed in the period before its own treatment.
    has_own = set(treated_rows["silo"][treated_rows["diff"].notna()])
    incomplete = [name for name, g in zip(silos, own_g) if n_rows[name] < len(complete) or (g >= 0 and name not in has_own)]
    return Prepared(differences.reset_index(drop=True), silos, own_g, incomplete, dates)


###########################################################################################
# Section 3: ATT(r,t), subaggregate ATTs and the aggregate ATT                            #
###########################################################################################

def estimate_att_rt(differences, weigh_controls, hc, policies):

    # The ATT(r,t) of every treated silo and period, with the standard error and p-value of the coefficient on treatment in a
    # regression of the differences of the treated silo and of its controls on an intercept and treatment
    treated = differences[differences["treat"] == 1].sort_values(["silo", "g", "t"], kind="stable")
    controls = differences[differences["treat"] == 0]
    cells = {pair: i for i, pair in enumerate(dict.fromkeys(zip(treated["g"], treated["t"])))}
    own = np.array([cells[pair] for pair in zip(treated["g"], treated["t"])])
    cell = np.array([cells.get(pair, -1) for pair in zip(controls["g"], controls["t"])])
    controls, cell = controls[cell >= 0], cell[cell >= 0]

    def sums(v):
        return np.bincount(cell, v, len(cells))

    difference = controls["diff"].to_numpy()
    v = controls["n"].to_numpy() if weigh_controls else np.ones(len(controls))
    weight = sums(v)
    mean_control = sums(v * difference) / weight
    resid = difference - mean_control[cell]
    n = 1 + sums(np.ones(len(controls)))
    att = treated["diff"].to_numpy() - mean_control[own]

    # The treated silo is fitted exactly, so it has leverage one, and HC2, HC3 and HC4 are not defined
    variance = sums((v * resid) ** 2) / weight**2
    with np.errstate(divide="ignore", invalid="ignore"):
        if hc == "hc1":
            variance = variance * n / (n - 2)
        elif hc != "hc0":
            variance = np.full(len(cells), np.nan)
        se = np.sqrt(variance)[own]
        pval = t_pvalue(att / se, n[own] - 2)

    # With one control silo there are no residuals. The standard error then comes from the variances that the two silos
    # estimated for their differences.
    single = n[own] == 2
    se[single] = pval[single] = np.nan
    if hc == "hc1" and single.any():
        control_var = np.zeros(len(cells))
        control_var[cell] = controls["var"]
        se[single] = two_silo_se(treated["var"].to_numpy()[single], control_var[own][single])
    return pd.DataFrame({
        "silo": treated["silo"].to_numpy(dtype=object), "g": treated["g"].to_numpy(), "t": treated["t"].to_numpy(),
        "event_time": treated["event_time"].to_numpy(), "policy": [policies[name] for name in treated["silo"]],
        "att": att, "se": se, "pval": pval, "n_t": treated["n_t"].to_numpy(), "n_controls": (n[own] - 1).astype(int)})


def silo_order(name):

    # Order of silo names: names first, then numbers in numerical order
    is_number = re.fullmatch(r"[+-]?\d+", name) is not None
    return (is_number, "" if is_number else name.lower(), int(name) if is_number else 0)


def staggered_compute(prepared, agg, weights, hc, notyet, policies, pool, nperm, ri_kernel_cutoff, verbose, rng):

    # Everything for staggered adoption. `weights` says at which levels weights are used, `policies` gives the policy of every
    # treated silo, and `pool` is the weighting of the policies in the pooled ATT (None for none). Returns a dictionary with
    # the estimates as arrays with the columns ATT, SE, p-value, jackknife SE, jackknife p-value and RI p-value.
    weigh_controls, weigh_atts = weights in ("diff", "both"), weights in ("att", "both")
    att_rt = estimate_att_rt(prepared.differences, weigh_controls, hc, policies)
    u = att_rt["n_t"].to_numpy() if weigh_atts else np.ones(len(att_rt))
    estimates = att_rt[["att", "se", "pval"]].to_numpy()

    # The groups of ATT(r,t)'s that are averaged, in the order of the output
    keys = AGGREGATIONS[agg][0]
    members = {}
    for row, key in enumerate(att_rt[["policy", *keys]].itertuples(index=False, name=None)):
        members.setdefault(key, []).append(row)

    def order(key):
        return (key[0], silo_order(key[1])) if agg == "region" else key

    groups = sorted(members, key=order)
    rows_of = [np.array(members[key]) for key in groups]
    names = sorted({key[0] for key in groups})
    policy_of = np.array([names.index(key[0]) for key in groups])

    # Subaggregate ATTs, and the aggregate ATT (one per policy for the policy aggregations)
    sub = np.array([mean_estimate(estimates[rows, 0], u[rows], hc, estimates[rows, 1], estimates[rows, 2]) for rows in rows_of])
    n_t = np.array([att_rt["n_t"].to_numpy()[rows].sum() for rows in rows_of])
    sub_weight = n_t if weigh_atts else np.ones(len(groups))
    top = np.array([mean_estimate(sub[own, 0], sub_weight[own], hc, sub[own, 1], sub[own, 2])
                    for own in (np.flatnonzero(policy_of == p) for p in range(len(names)))])
    omega = pooled = None
    if pool is not None:
        omega = np.array([policy_weight(att_rt[att_rt["policy"] == name], pool) for name in names], dtype=float)
        omega = omega / omega.sum()
        pooled = mean_estimate(top[:, 0], omega, hc, top[:, 1], top[:, 2])

    # Jackknife and randomization inference for all of these
    model = StaggeredModel(prepared, att_rt, groups, names, agg, weigh_controls, weigh_atts, notyet, policies, pool)
    sub_jackknife, top_jackknife, pool_jackknife = staggered_jackknife(model, att_rt, rows_of, policy_of, sub[:, 0], top[:, 0])
    sub_ri, top_ri, pool_ri, n_used = np.full(len(groups), np.nan), np.full(len(names), np.nan), None, np.nan
    if not prepared.incomplete:
        sub_ri, top_ri, pool_ri, n_used = staggered_ri(model, sub[:, 0], top[:, 0], nperm, ri_kernel_cutoff, verbose, rng)
    else:
        warn("Randomization inference is not possible. The following silos are missing differences that it needs: "
             f"{join(prepared.incomplete)}")
    if pool is not None:
        pooled = np.array([*pooled, *pool_jackknife(pooled[0]), pool_ri(pooled[0]) if pool_ri else np.nan])

    # The weight of every subaggregate ATT in its aggregate ATT
    share = np.full(len(groups), np.nan)
    if weigh_atts:
        share = sub_weight / np.bincount(policy_of, sub_weight)[policy_of]
    return {"policies": names, "agg": np.column_stack([top, top_jackknife, top_ri]), "pooled": pooled, "omega": omega,
            "groups": groups, "sub": np.column_stack([sub, sub_jackknife, sub_ri]), "sub_weight": share,
            "att_rt": att_rt, "nperm": n_used}


def policy_weight(own, pool):

    # The weight of a policy in the pooled ATT, from its ATT(r,t)'s
    if pool == "treated_obs":
        return own["n_t"].sum()
    return {"equal": 1, "treated_cells": len(own), "treated_regions": own["silo"].nunique()}[pool]


###########################################################################################
# Section 4: The estimates for any assignment of the treatment times                      #
#                                                                                         #
# An assignment is a row of `g`, the period from which each silo is treated (-1 for       #
# never), and a row of `policy`, the number of each silo's policy. The differences do not #
# depend on the assignment, so the estimates for all assignments come from products of    #
# matrices with one row per assignment and matrices with one row per silo.                #
###########################################################################################

class StaggeredModel:

    def __init__(self, prepared, att_rt, groups, names, agg, weigh_controls, weigh_atts, notyet, policies, pool):
        differences = prepared.differences
        self.agg, self.notyet, self.weigh_atts, self.pool = agg, notyet, weigh_atts, pool
        self.silos, self.own_g = prepared.silos, prepared.own_g
        cells = att_rt[["g", "t", "event_time"]].drop_duplicates().sort_values(["g", "t"])
        self.g, self.t = cells["g"].to_numpy(), cells["t"].to_numpy()

        # The differences as silo by cell matrices
        cell_number = {pair: i for i, pair in enumerate(zip(self.g, self.t))}
        silo_number = {name: i for i, name in enumerate(self.silos)}
        position = (np.array([silo_number[name] for name in differences["silo"]]),
                    np.array([cell_number[pair] for pair in zip(differences["g"], differences["t"])]))

        def by_cell(values):
            out = np.zeros((len(self.silos), len(cells)))
            out[position] = values
            return out

        self.valid = by_cell(1)
        self.d = by_cell(differences["diff"])
        self.n_t = by_cell(differences["n_t"]) if weigh_atts or pool == "treated_obs" else self.valid
        self.u = self.n_t if weigh_atts else self.valid
        self.v = by_cell(differences["n"]) if weigh_controls else self.valid

        # The group of every cell, for the aggregations that group cells
        keys = [key for key in AGGREGATIONS[agg][0] if key != "silo"]
        cell_keys = list(cells[keys].itertuples(index=False, name=None)) if keys else [()] * len(cells)
        numbers = {key: i for i, key in enumerate(dict.fromkeys(cell_keys))}
        self.n_groups, self.n_policies = len(numbers), len(names)
        self.in_group = np.array([[numbers[key] == i for i in range(len(numbers))] for key in cell_keys], dtype=float)

        # Policies without any estimate come after the others
        all_names = list(dict.fromkeys([*names, *sorted(set(policies.values()))]))
        self.own_policy = np.array([all_names.index(policies[name]) if g >= 0 else -1 for name, g in zip(self.silos, self.own_g)])

        # The group and policy, silo, and cell of every subaggregate ATT, and the cell of every ATT(r,t)
        by_silo = agg in ("region", "rgt")
        self.sub_group = np.array([0 if by_silo else numbers[key[1:]] for key in groups])
        self.sub_policy = np.array([names.index(key[0]) for key in groups])
        self.sub_silo = np.array([silo_number[key[1]] for key in groups]) if by_silo else None
        self.sub_cell = np.array([cell_number[key[2:]] for key in groups]) if agg == "rgt" else None
        self.att_cell = np.array([cell_number[pair] for pair in zip(att_rt["g"], att_rt["t"])])

    def control_means(self, g):

        # For every assignment and cell, the mean of the control silos' differences, and whether there is any control silo
        v_d = self.v * self.d
        if self.notyet:
            weight, total = np.zeros((len(g), len(self.t))), np.zeros((len(g), len(self.t)))
            for t in np.unique(self.t):
                at_t = self.t == t
                is_control = ((g == -1) | (g > t)).astype(float)
                weight[:, at_t] = is_control @ self.v[:, at_t]
                total[:, at_t] = is_control @ v_d[:, at_t]
        else:
            is_control = (g == -1).astype(float)
            weight, total = is_control @ self.v, is_control @ v_d
        defined = weight > 0
        return np.divide(total, weight, out=np.zeros_like(total), where=defined), defined.astype(float)

    def cell_estimates(self, g, policy):

        # The estimates for every assignment, for the aggregations that group cells: subaggregate ATTs, the ATT of every policy
        # (with one policy, the aggregate ATT), and the pooled ATT across policies. Undefined estimates are NaN.
        means, defined = self.control_means(g)
        total, weight, n_t = (np.zeros((self.n_policies, len(g), self.n_groups)) for _ in range(3))
        pool_weight = np.ones((len(g), self.n_policies)) if self.pool == "equal" else np.zeros((len(g), self.n_policies))
        u_d = self.u * self.d
        for period in np.unique(self.g):
            k = self.g == period
            has_controls, in_group = defined[:, k], self.in_group[k]
            valid, u, ud, treated_obs = self.valid[:, k], self.u[:, k], u_d[:, k], self.n_t[:, k]
            for p in range(self.n_policies):
                treated = ((g == period) & (policy == p)).astype(float)
                cell_weight = (treated @ u) * has_controls
                total[p] += ((treated @ ud) * has_controls - means[:, k] * cell_weight) @ in_group
                weight[p] += cell_weight @ in_group
                n_t[p] += ((treated @ treated_obs) * has_controls) @ in_group
                if self.pool == "treated_cells":
                    pool_weight[:, p] += ((treated @ valid) * has_controls).sum(axis=1)
                elif self.pool == "treated_regions":
                    pool_weight[:, p] += (treated * (has_controls @ valid.T > 0)).sum(axis=1)
        groups = np.divide(total, weight, out=np.full_like(total, np.nan), where=weight > 0)
        by_policy = np.column_stack([mean_of_defined(groups[p], n_t[p] if self.weigh_atts else np.ones_like(n_t[p]))
                                     for p in range(self.n_policies)])
        if self.pool == "treated_obs":
            pool_weight = n_t.sum(axis=2).T
        return groups[self.sub_policy, :, self.sub_group].T, by_policy, mean_of_defined(by_policy, pool_weight) if self.pool else None

    def silo_sums(self, g, means, defined):

        # For every assignment and silo, the sum of the silo's ATT(r,t)'s (times their weights), of these weights, and of the
        # numbers of treated observations. They are zero for silos that the assignment does not treat.
        total, weight, n_t = (np.zeros(g.shape) for _ in range(3))
        u_d = self.u * self.d
        for period in np.unique(self.g):
            k = self.g == period
            treated = g == period
            weight += treated * (defined[:, k] @ self.u[:, k].T)
            n_t += treated * (defined[:, k] @ self.n_t[:, k].T)
            total += treated * (defined[:, k] @ u_d[:, k].T - means[:, k] @ self.u[:, k].T)
        return total, weight, n_t

    def silo_aggregate(self, g):

        # The aggregate ATT of agg="region" or "rgt" for every assignment
        total, weight, n_t = self.silo_sums(g, *self.control_means(g))
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.agg == "rgt":
                return total.sum(axis=1) / weight.sum(axis=1)  # the mean of all ATT(r,t)'s
            return mean_of_defined(total / weight, n_t if self.weigh_atts else np.ones(g.shape))

    def silo_placebos(self, g, u):

        # The estimates of agg="region" and "rgt" for every assignment. An assignment does not say which silo takes the place of
        # which treated silo. One of the silos that it gives the same treatment time is therefore picked at random (with the
        # random numbers `u`, one per assignment and treated silo), and stands in for the treated silo in all of its periods.
        means, defined = self.control_means(g)
        total, weight, n_t = self.silo_sums(g, means, defined)
        sub, sub_weight = np.full((len(g), len(self.sub_silo)), np.nan), np.zeros((len(g), len(self.sub_silo)))
        for j, silo in enumerate(dict.fromkeys(self.sub_silo)):
            pick = pick_silos((g == self.own_g[silo]) & (weight > 0), u[:, j])
            rows = np.flatnonzero(pick >= 0)
            pick = pick[rows]
            for i in np.flatnonzero(self.sub_silo == silo):
                if self.agg == "region":
                    sub[rows, i] = total[rows, pick] / weight[rows, pick]
                    sub_weight[rows, i] = n_t[rows, pick]
                else:
                    k = self.sub_cell[i]
                    known = (defined[rows, k] > 0) & (self.valid[pick, k] > 0)
                    sub[rows, i] = np.where(known, self.d[pick, k] - means[rows, k], np.nan)
                    sub_weight[rows, i] = self.n_t[pick, k]
        aggregate = mean_of_defined(sub, sub_weight if self.weigh_atts else np.ones_like(sub))
        return sub, aggregate[:, None], None


def pick_silos(candidate, u):

    # Pick one of the True columns in every row of `candidate`, given a uniform random number per row. Returns -1 for rows
    # without any.
    counts = candidate.sum(axis=1)
    wanted = np.floor(u * counts) + 1
    found = candidate & (np.cumsum(candidate, axis=1) == wanted[:, None])
    return np.where(counts > 0, found.argmax(axis=1), -1)


###########################################################################################
# Section 5: Jackknife                                                                    #
###########################################################################################

def staggered_jackknife(model, att_rt, rows_of, policy_of, sub_att, top_att):

    # Every estimate is computed again without each of the silos in turn. Returns the standard errors and p-values of the
    # subaggregate and of the aggregate ATTs, and a function that gives those of the pooled ATT.
    sub, top = np.full((len(sub_att), 2), np.nan), np.full((len(top_att), 2), np.nan)
    nothing = sub, top, lambda att: (np.nan, np.nan)
    later = model.notyet & (model.own_g[:, None] > model.t)
    is_control = (model.valid == 1) & ((model.own_g == -1)[:, None] | later)
    silo = att_rt["silo"].to_numpy(dtype=object)

    def n_silos(rows):
        # The numbers of treated and of control silos behind a set of ATT(r,t)'s
        return len(set(silo[rows])), int(is_control[:, model.att_cell[rows]].any(axis=1).sum())

    if not enough_silos_for_jackknife(*n_silos(np.arange(len(att_rt)))):
        return nothing

    # Row s leaves out silo s, as a treated and as a control silo
    n = len(model.silos)
    g = np.tile(model.own_g, (n, 1))
    np.fill_diagonal(g, -2)
    if model.agg in ("region", "rgt"):
        estimates = model.silo_aggregate(g)
        top[0] = jackknife_se_pval(estimates[np.isfinite(estimates)], top_att[0])
        return nothing
    sub_estimates, top_estimates, pooled = model.cell_estimates(g, np.tile(model.own_policy, (n, 1)))

    # A subaggregate ATT, or the ATT of a policy, needs two treated and two control silos, and an estimate without any one silo.
    # The aggregate and the pooled ATT use the silos that can be left out.
    for i, rows in enumerate(rows_of):
        if np.isfinite(sub_estimates[:, i]).all() and min(n_silos(rows)) >= 2:
            sub[i] = jackknife_se_pval(sub_estimates[:, i], sub_att[i])
    if not is_policy_agg(model.agg):
        estimates = top_estimates[:, 0]
        top[0] = jackknife_se_pval(estimates[np.isfinite(estimates)], top_att[0])
        return nothing
    for p in range(len(top_att)):
        rows = np.concatenate([rows for rows, own in zip(rows_of, policy_of) if own == p])
        if np.isfinite(top_estimates[:, p]).all() and min(n_silos(rows)) >= 2:
            top[p] = jackknife_se_pval(top_estimates[:, p], top_att[p])
    return sub, top, lambda att: jackknife_se_pval(pooled[np.isfinite(pooled)], att)


###########################################################################################
# Section 6: Randomization inference                                                      #
###########################################################################################

# Assignments are evaluated in batches of this size, to limit the memory used
BATCH_SIZE = 500


def staggered_ri(model, sub_att, top_att, nperm, ri_kernel_cutoff, verbose, rng):

    # Every estimate is computed again for other assignments of the treatment times (and policies) to the silos. Returns the
    # p-values of the subaggregate and of the aggregate ATTs, a function that gives that of the pooled ATT, and the number of
    # assignments.
    g, policy = label_assignments(model.own_g, model.own_policy, nperm, rng)
    nperm = len(g)
    by_silo = model.agg in ("region", "rgt")
    if by_silo:
        u = uniforms(rng, nperm, len(set(model.sub_silo)))

    # A batch also ends wherever a progress message is due
    message_at = set(range(verbose, nperm + 1, verbose)) if verbose else set()
    ends = sorted({*range(BATCH_SIZE, nperm + 1, BATCH_SIZE), *message_at, nperm})
    placebos = []
    for start, end in zip([0, *ends], ends):
        batch = slice(start, end)
        placebos.append(model.silo_placebos(g[batch], u[batch]) if by_silo else model.cell_estimates(g[batch], policy[batch]))
        if end in message_at:
            print(f"Completed {end} of {nperm} permutations")
    sub, top = (np.concatenate([batch[level] for batch in placebos]) for level in (0, 1))

    def pool(att):
        return ri_pvalue(np.concatenate([batch[2] for batch in placebos]), att, ri_kernel_cutoff)

    return (np.array([ri_pvalue(sub[:, i], att, ri_kernel_cutoff) for i, att in enumerate(sub_att)]),
            np.array([ri_pvalue(top[:, p], att, ri_kernel_cutoff) for p, att in enumerate(top_att)]), pool, nperm)
