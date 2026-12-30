###########################################################################################
# stage_three.py: undid_stage_three(), which combines the CSV files of all silos          #
#                                                                                         #
#   Section 1: undid_stage_three()                                                        #
#   Section 2: Checks of the arguments                                                    #
#   Section 3: Checks of the CSV files                                                    #
#                                                                                         #
# Papers referred to in the comments of the package:                                      #
#   Karim, Webb, Austin & Strumpf (2026), "Difference-in-Differences with Unpoolable      #
#       Data" (the UN-DID paper)                                                          #
#   Karim & Webb (2026), "Good Controls Gone Bad: Difference-in-Differences with          #
#       Covariates" (the DID-INT paper)                                                   #
#   MacKinnon & Webb (2020), "Randomization inference for difference-in-differences       #
#       with few treated clusters"                                                        #
#   Racine & MacKinnon (2007), "Inference via kernel smoothing of bootstrap P values"     #
###########################################################################################

from collections.abc import Mapping
from numbers import Number, Real

import numpy as np

from ._messages import UndidError, as_list, check_flag, check_option, join, label, warn
from .common_adoption import common_adoption_cells, common_adoption_compute
from .csv_files import combine_diff_data, combine_trends_data
from .periods import format_dates
from .results import build_result
from .staggered_adoption import (
    AGGREGATIONS,
    blended_differences,
    is_policy_agg,
    prepare_differences,
    region_differences,
    staggered_compute,
)

###########################################################################################
# Section 1: undid_stage_three()                                                          #
###########################################################################################

def undid_stage_three(dir_path, agg="cohort", weights=None, covariates=False, notyet=False, nperm=999, verbose=500, seed=None,
                      check_anon_size=False, hc="hc1", only=None, omit=None, ri_kernel_cutoff=99, implementation=None,
                      treated_policies=None, combine_policies=False, policy_weighting="equal"):
    """Compute the average effect of treatment on the treated (ATT) from the CSV files of all silos.

    Parameters
    ----------
    dir_path : str
        The folder with the ``filled_diff_df_*.csv`` and ``trends_data_*.csv`` files of all silos.
    agg : str, default "cohort"
        How ATTs are aggregated under staggered adoption. The options and their subaggregate ATTs are:

        - ``"cohort"``: one for each treatment time
        - ``"region"``: one for each treated silo
        - ``"simple"``: one for each treatment time and period
        - ``"rgt"``: one for each treated silo and period, i.e. the ATT(r,t)'s
        - ``"time"``: one for each number of periods since treatment
        - ``"calendar"``: one for each period
        - ``"policy"``: none, but one ATT for each policy (see `treated_policies`)
        - ``"policy_cohort"``, ``"policy_gt"``, ``"policy_time"``, ``"policy_calendar"``: one ATT for each policy, with the
          subaggregate ATTs of ``"cohort"``, ``"simple"``, ``"time"`` and ``"calendar"`` within each policy

        Under common adoption there are no subaggregate ATTs, and the policy options all give one ATT for each policy.
    weights : {"both", "diff", "att", "none"}, optional
        ``"diff"`` weights the control silos of each ATT(r,t) by their numbers of observations, ``"att"`` weights the
        ATT(r,t)'s by the numbers of treated observations, and ``"both"`` does both. Under common adoption, every option other
        than ``"none"`` weights by the number of observations of each silo and period. Defaults to the choice made in
        `create_diff_df`.
    covariates : bool, default False
        Whether to use the estimates that adjust for the covariates.
    notyet : bool, default False
        If True, silos that are treated later are used as controls before their treatment, in addition to the never-treated
        silos.
    nperm : int, default 999
        The number of assignments of the treatment times for the randomization inference. If there are fewer, all are used.
    verbose : int or None, default 500
        Print the progress of the randomization inference once every `verbose` permutations. None for no messages.
    seed : int, optional
        The seed of the random numbers for the randomization inference.
    check_anon_size : bool, default False
        If True, print the `anonymize_size` of the silos.
    hc : {"hc1", "hc0", "hc2", "hc3", "hc4"} or int, default "hc1"
        The heteroskedasticity-consistent covariance matrix estimator.
    only, omit : str or list of str, optional
        The silos to use, or to leave out.
    ri_kernel_cutoff : int or None, default 99
        The randomization inference p-values are kernel-smoothed if fewer than this number of permutations are used. None or 0
        for no smoothing.
    implementation : {"blended", "region"}, optional
        How the covariates enter under staggered adoption, see `create_diff_df`. Defaults to the choice made there
        (``"blended"`` if it was ``"both"``).
    treated_policies : dict, optional
        For the policy options of `agg`: the policy of every treated silo, such as ``{"71": "A", "58": "B"}``.
    combine_policies : bool, default False
        For the policy options of `agg`: if True, also compute a pooled ATT, the average of the ATTs of the policies.
    policy_weighting : {"equal", "treated_obs", "treated_cells", "treated_regions"}, default "equal"
        The weights of the policies in the pooled ATT: equal, or their numbers of treated observations, of ATT(r,t)'s or of
        treated silos.

    Returns
    -------
    UndidResult
        The estimates, with the methods ``summary()``, ``coef()``, ``stderror()`` and ``plot()``.

    Notes
    -----
    **Staggered adoption.** For every treated silo r and every period t from its treatment on, ATT(r,t) is the change in the
    silo's outcome since the period before treatment, minus the average change of its control silos. The subaggregate ATTs
    chosen with `agg` are averages of ATT(r,t)'s, and the aggregate ATT is an average of the subaggregate ATTs. See Karim, Webb,
    Austin & Strumpf (2026) and Karim & Webb (2026).

    **Common adoption.** The aggregate ATT is the coefficient on the treatment indicator in a regression of the mean outcomes of
    every silo and period on silo and time fixed effects. See Section 5.1 of Karim, Webb, Austin & Strumpf (2026). This is also
    used if all silos for which an ATT can be computed have the same treatment time.

    **Inference.** The jackknife leaves out one silo at a time. It needs at least two treated and two control silos, also for
    each subaggregate ATT. The randomization inference p-value is the share of assignments of the treatment times (counting the
    actual one) with an estimate at least as large as the actual estimate in absolute value (MacKinnon & Webb 2020). It is
    kernel-smoothed (Racine & MacKinnon 2007) if there are few assignments. The standard error of a single ATT(r,t) is not
    defined for ``"hc2"``, ``"hc3"`` and ``"hc4"``. Estimates that cannot be computed are NaN.

    Examples
    --------
    >>> result = undid_stage_three("folder with the files", covariates=True, seed=1)
    >>> print(result)       # a summary
    >>> result.sub          # the subaggregate ATTs as a table
    >>> result.plot("event")
    """
    for name, value in (("covariates", covariates), ("notyet", notyet), ("check_anon_size", check_anon_size),
                        ("combine_policies", combine_policies)):
        check_flag(value, name)
    agg = parse_agg(agg)
    hc = parse_hc(hc)
    nperm = parse_count(nperm, "nperm")
    verbose = None if verbose in (None, False, 0) else parse_count(verbose, "verbose")
    ri_kernel_cutoff = parse_cutoff(ri_kernel_cutoff)
    if implementation is not None:
        implementation = check_option(implementation, "implementation", ("blended", "region"))
    if weights is not None:
        weights = check_option(weights, "weights", ("none", "diff", "att", "both"))
    policy_weighting = check_option(policy_weighting, "policy_weighting", ("equal", "treated_obs", "treated_cells", "treated_regions"))
    if not combine_policies and policy_weighting != "equal":
        raise UndidError("'policy_weighting' only applies with combine_policies=True.")

    # Read and combine the CSV files
    diff_df = combine_diff_data(dir_path)
    trends = combine_trends_data(dir_path, covariates)
    if diff_df is None and trends is None:
        raise UndidError(f"No filled diff_df or trends data CSV files found in: {dir_path}")
    treated_silos = [] if diff_df is None else diff_df["silo_name"][diff_df["treat"] == 1].tolist()
    treated_silos += [] if trends is None else trends["silo_name"][trends["treatment_date"].notna()].tolist()
    treated_silos = list(dict.fromkeys(treated_silos))
    silos = {silo for table in (diff_df, trends) if table is not None for silo in table["silo_name"]}
    only, omit = match_silos(only, "only", silos), match_silos(omit, "omit", silos)
    diff_df, trends = (select_silos(table, only, omit) for table in (diff_df, trends))
    if (diff_df is None or len(diff_df) == 0) and (trends is None or len(trends) == 0):
        raise UndidError("No data remaining after applying 'only' and 'omit'. Check that the silo names match those in the data.")

    # Which estimates of the silos to use. Under common adoption, there are only the trends data.
    source = diff_df if trends is None else trends
    listed = source["implementation"].iloc[0] if "implementation" in source.columns else "NA"
    if implementation is None:
        implementation = "blended" if listed == "NA" else listed.split(";")[0]
    one_treatment_time = trends is None or trends["treatment_date"].nunique() <= 1
    use_trends = diff_df is None or implementation == "region"
    if use_trends:
        check_trends(trends, covariates, dir_path)
        if implementation == "blended" and not one_treatment_time:
            raise UndidError(f'No filled diff_df CSV files found in: {dir_path}. They are needed for implementation="blended". '
                             'implementation="region" only needs the trends data.')

    check_same_periods(trends)
    if use_trends:
        warn_missing_files(diff_df, trends, "filled_diff_df", "trends_data")
    else:
        warn_missing_files(trends, diff_df, "trends_data", "filled_diff_df")

    # Policies, and the weights that can be used
    by_policy = is_policy_agg(agg)
    policies = parse_policies(treated_policies, treated_silos, by_policy)
    pool = policy_weighting if by_policy and combine_policies else None
    if weights is None:
        # (trends data from undidR 3 do not have the choice of stage one)
        chosen = trends if trends is not None and "weights" in trends.columns else diff_df
        weights = check_option(chosen["weights"].iloc[0], "weights", ("none", "diff", "att", "both"))
    date_format = source["date_format"].iloc[0]

    # The differences of the silos under staggered adoption
    prepared = None
    if not use_trends:
        weights = available_weights(weights, diff_df)
        needed = ["diff", *(["n"] if weights in ("diff", "both") else []),
                  *(["n_t"] if weights in ("att", "both") or pool == "treated_obs" else [])]
        differences, dates = blended_differences(diff_df, covariates)
        prepared = prepare_differences(differences, dates, notyet, needed, format_dates(dates, date_format))
    elif not one_treatment_time:
        differences, dates = region_differences(trends)
        prepared = prepare_differences(differences, dates, notyet, ["diff", "n", "n_t"], format_dates(dates, date_format))
    # Treated silos without an ATT are left out. If this leaves a single treatment time, it is common adoption, which needs the
    # trends data.
    if prepared is not None and trends is not None and "lambda_covariates" in trends.columns and (
            len(np.unique(prepared.own_g[prepared.own_g >= 0])) == 1):
        trends = trends[trends["treatment_date"].isna() | trends["silo_name"].isin(prepared.silos)]
        check_trends(trends, covariates, dir_path)
        prepared = None
    if check_anon_size:
        print("The anonymize_size of every silo:")
        print(source[["silo_name", "anonymize_size"]].drop_duplicates().to_string(index=False))

    # A generator of its own, which leaves NumPy's global random numbers alone
    rng = np.random.default_rng(seed)
    if prepared is None:
        if notyet:
            warn("'notyet' is not applicable to a common treatment time.")
            notyet = False
        adoption, agg = "common", "policy" if by_policy else "none"
        cells = common_adoption_cells(trends, weights, policies)
        results = common_adoption_compute(cells, by_policy, pool, nperm, hc, ri_kernel_cutoff, rng)
    else:
        if agg == "none":
            warn("'agg' cannot be \"none\" for staggered adoption. Setting agg to \"cohort\".")
            agg = "cohort"
        adoption = "staggered"
        results = staggered_compute(prepared, agg, weights, hc, notyet, policies, pool, nperm, ri_kernel_cutoff, verbose, rng)

    if trends is None:
        first, last = diff_df["start_time"].iloc[0], diff_df["end_time"].iloc[0]
    else:
        first, last = format_dates([trends["time"].min(), trends["time"].max()], date_format)
    specs = {"agg": agg, "adoption": adoption, "implementation": implementation, "weights": weights,
             "covariates": used_covariates(source) if covariates else [], "notyet": notyet, "hc": hc,
             "period": source["freq"].iloc[0], "start_date": first, "end_date": last, "nperm": results["nperm"], "seed": seed,
             "combine_policies": pool is not None, "policy_weighting": policy_weighting, "date_format": date_format}
    return build_result(results, specs, prepared, None if use_trends else diff_df, trends)


###########################################################################################
# Section 2: Checks of the arguments                                                      #
###########################################################################################

def parse_agg(agg):

    # The aggregation, with other names for some of them
    others = {"g": "cohort", "gt": "simple", "silo": "region", "sgt": "rgt"}
    agg = agg.strip().lower() if isinstance(agg, str) else agg
    if agg in others:
        return others[agg]
    if agg == "none":
        return agg
    return check_option(agg, "agg", tuple(AGGREGATIONS))


def parse_hc(hc):
    if isinstance(hc, Number) and not isinstance(hc, bool):
        hc = f"hc{hc}"
    return check_option(hc, "hc", ("hc0", "hc1", "hc2", "hc3", "hc4"))


def parse_count(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not value >= 1 or round(value) != value:
        raise UndidError(f"'{name}' must be a positive integer.")
    return int(value)


def parse_cutoff(ri_kernel_cutoff):
    if ri_kernel_cutoff is None or ri_kernel_cutoff is False:
        return 0
    if isinstance(ri_kernel_cutoff, bool) or not isinstance(ri_kernel_cutoff, Real) or not ri_kernel_cutoff >= 0:
        raise UndidError("'ri_kernel_cutoff' must be a non-negative number, or None for no smoothing.")
    return ri_kernel_cutoff


def parse_policies(treated_policies, treated_silos, by_policy):

    # The policy of every treated silo. Without `treated_policies` all have the same policy.
    if treated_policies is None or not by_policy:
        return dict.fromkeys(treated_silos, "1")
    if not isinstance(treated_policies, Mapping):
        raise UndidError('\'treated_policies\' must be a dictionary with the policy of every treated silo, such as '
                         '{"71": "A", "58": "B"}.')
    policies = {label(silo): label(policy) for silo, policy in treated_policies.items()}
    unknown = [silo for silo in policies if silo not in treated_silos]
    if unknown:
        raise UndidError(f"'treated_policies' names silos that are not treated silos in the data: {join(unknown)}")
    without = [silo for silo in treated_silos if not policies.get(silo)]
    if without:
        raise UndidError(f"'treated_policies' has no policy for the following treated silos: {join(without)}")
    return policies


###########################################################################################
# Section 3: Checks of the CSV files                                                      #
###########################################################################################

def match_silos(names, argument, silos):

    # The names in `only` or `omit` as text, with a warning about names that are not in the data
    if names is None:
        return None
    names = [label(name) for name in as_list(names)]
    unknown = [name for name in names if name not in silos]
    if unknown:
        warn(f"The following names in '{argument}' are not silos in the data: {join(unknown)}")
    return names


def select_silos(table, only, omit):

    # The rows of the silos in `only` and not in `omit`
    if table is None:
        return None
    if only is not None:
        table = table[table["silo_name"].isin(only)]
    if omit is not None:
        table = table[~table["silo_name"].isin(omit)]
    return table.reset_index(drop=True)


def check_trends(trends, covariates, folder):

    # Do the trends data have what the estimates need?
    if trends is None or "lambda_covariates" not in trends.columns:
        raise UndidError(f"The trends data CSV files in {folder} are missing or come from an earlier version of undidR or undid. "
                         "The silos need to run stage two with a current version.")
    if covariates:
        without = trends.groupby("silo_name", sort=False)["lambda_covariates"].count()
        without = without.index[without == 0]
        if len(without) > 0:
            raise UndidError(f"No values of lambda_covariates found in the trends data of: {join(without)}. These silos need to run "
                             "undid_stage_two() with covariates, or set covariates=False.")
    if not trends["treatment_date"].dropna().isin(trends["time"]).all():
        raise UndidError("No period in the trends data CSV files starts at the treatment time. The silos need to run stage two with "
                         "a current version.")


def check_same_periods(trends):

    # Were the files of all silos made with the same empty_diff_df.csv? They then have the same length of a period, and the same
    # periods between the first and the last one that they share. (Files from undidR 3 are not compared.)
    if trends is None or "implementation" not in trends.columns:
        return
    trends = trends[trends["implementation"] != "NA"]
    periods = {silo: (rows["freq"].iloc[0], tuple(np.unique(rows["time"].to_numpy())))
               for silo, rows in trends.groupby("silo_name", sort=False)}
    if not periods:
        return
    usual_freq, usual = max(periods.values(), key=list(periods.values()).count)

    def differs(freq, own):
        first, last = max(own[0], usual[0]), min(own[-1], usual[-1])
        return freq != usual_freq or ([t for t in own if first <= t <= last] != [t for t in usual if first <= t <= last])

    different = [silo for silo, (freq, own) in periods.items() if differs(freq, own)]
    if different:
        raise UndidError("The files of the following silos were made with another empty_diff_df.csv than those of the other silos, as they "
                         f"have other periods: {join(different)}. All silos need to run undid_stage_two() with the same "
                         "empty_diff_df.csv.")


def warn_missing_files(table, used, name, used_name):

    # Silos that have only one of the two kinds of files, and not the one that is used
    if table is None:
        return
    absent = [silo for silo in table["silo_name"].unique() if silo not in set(used["silo_name"])]
    if absent:
        warn(f"The following silos have a {name} CSV file but no {used_name} CSV file in the folder, so they are left out: {join(absent)}")


def used_covariates(source):

    # The covariates, from a silo that ran stage two with covariates
    listed = [text for text in source["covariates"] if text not in ("none", "NA", "")]
    return listed[0].split(";") if listed else []


def available_weights(weights, diff_df):

    # The weights that can be used, given which numbers of observations are in the filled diff_df CSV files
    levels = {"none": [], "diff": ["n"], "att": ["n_t"], "both": ["n", "n_t"]}
    absent = [name for name in levels[weights] if diff_df[name].isna().all()]
    if not absent:
        return weights
    possible = [name for name in levels[weights] if name not in absent]
    chosen = next(name for name, level in levels.items() if level == possible)
    warn(f"The weights \"{weights}\" need values for {join(absent, ' and ')}, but all of these are missing. Setting weights to "
         f"\"{chosen}\".")
    return chosen
