###########################################################################################
# stage_two.py: undid_stage_two(), which every silo runs on its own data                  #
#                                                                                         #
#   Section 1: undid_stage_two()                                                          #
#   Section 2: The silo's data: missing values, dates and categorical covariates          #
#   Section 3: Filling the CSV files                                                      #
###########################################################################################

import re
from typing import NamedTuple

import numpy as np
import pandas as pd
from pandas.api import types

from ._messages import UndidError, as_list, check_flag, join, label, warn
from .csv_files import output_path, read_diff_df, write_csv
from .first_stage import demean_by_period, time_effects, two_period_difference, warn_collinear, without_covariates
from .periods import analysis_periods, check_date_format, format_dates, match_dates, match_treatment_times, parse_dates

###########################################################################################
# Section 1: undid_stage_two()                                                            #
###########################################################################################

class StageTwoResult(NamedTuple):
    """The contents of the CSV files that `undid_stage_two` creates.

    Attributes
    ----------
    diff_df : pandas.DataFrame or None
        The filled diff_df, or None if only the trends data are needed.
    trends_data : pandas.DataFrame
        The trends data.
    """

    diff_df: pd.DataFrame | None
    trends_data: pd.DataFrame


def undid_stage_two(empty_diff_filepath, silo_name, silo_df, time_column, outcome_column, silo_date_format=None,
                    consider_covariates=True, filepath=None, anonymize_weights=False, anonymize_size=5, factor=None):
    """Compute what the analysis needs from the data of one silo.

    Creates ``filled_diff_df_{silo_name}.csv``, with the differences in mean outcomes between periods, and
    ``trends_data_{silo_name}.csv``, with the mean outcome of every period. The silo sends them back for
    `undid_stage_three`. Under common adoption, and if only ``implementation="region"`` was chosen in `create_diff_df`, only
    the trends data are needed, and only that file is created.

    Parameters
    ----------
    empty_diff_filepath : str
        The path of the ``empty_diff_df.csv``.
    silo_name : str
        The name of the silo, as in the ``empty_diff_df.csv``.
    silo_df : pandas.DataFrame
        The data of the silo, one row per observation. Covariates must have the names used in the ``empty_diff_df.csv``.
    time_column : str
        The column with the dates: dates, strings in the format `silo_date_format`, or years as numbers.
    outcome_column : str
        The column with the outcome.
    silo_date_format : str, optional
        The format of the dates in `time_column`, such as ``"yyyy-mm-dd"``. Only needed if they are strings.
        `undid_date_formats` lists the formats.
    consider_covariates : bool, default True
        If False, nothing is computed with covariates.
    filepath : str, optional
        The folder to save the CSV files in. Defaults to a temporary folder.
    anonymize_weights : bool, default False
        If True, the numbers of observations in the CSV files are rounded to multiples of `anonymize_size`.
    anonymize_size : int, default 5
        See `anonymize_weights`. It is also the smallest number that is reported.
    factor : str or list of str, optional
        Covariates whose numbers stand for categories.

    Returns
    -------
    StageTwoResult
        A named tuple with the tables ``diff_df`` (None if it is not needed) and ``trends_data``.

    Notes
    -----
    Covariates with text or a categorical dtype, and those named in `factor`, are turned into dummy variables, leaving out the
    first category (in the order of the categories of a categorical dtype, and sorted otherwise).

    Rows with missing or infinite values in the columns used are left out, with a warning. Empty text is missing. Covariates
    that are collinear with earlier ones are left out as well, with a warning.

    The column ``lambda_covariates`` of the trends data holds the covariate-adjusted mean outcome of every period.

    Examples
    --------
    >>> result = undid_stage_two("empty_diff_df.csv", "71", data, time_column="year", outcome_column="coll")
    >>> result.trends_data
    """
    check_flag(anonymize_weights, "anonymize_weights")
    check_flag(consider_covariates, "consider_covariates")
    if isinstance(anonymize_size, bool) or not types.is_number(anonymize_size) or round(anonymize_size) < 1:
        raise UndidError("'anonymize_size' must be a positive integer.")
    silo_name = label(silo_name)
    diff_path = output_path(filepath, f"filled_diff_df_{silo_name}.csv")
    trends_path = output_path(filepath, f"trends_data_{silo_name}.csv")

    diff_df = read_diff_df(empty_diff_filepath)
    names = diff_df["silo_name"].unique()
    diff_df = diff_df[diff_df["silo_name"] == silo_name].reset_index(drop=True)
    if len(diff_df) == 0:
        raise UndidError(f"The silo_name {silo_name!r} is not in the empty_diff_df.csv, which has: {join(names)}")
    own = diff_df.iloc[0]
    common_adoption = "common_treatment_time" in diff_df.columns
    date_format = check_date_format(own["date_format"], "date_format")

    # The data
    covariates = [] if not consider_covariates or own["covariates"] in ("none", "", "NA") else own["covariates"].split(";")
    covariates = list(dict.fromkeys(covariates))
    y, time, x = silo_columns(silo_df, time_column, outcome_column, covariates)
    x, x_names = expand_covariates(x, factor_covariates(factor, covariates), len(y))
    dates = silo_dates(time, time_column, silo_date_format)

    # Match the dates of the silo to the periods of the analysis
    start, end = parse_dates([own["start_time"], own["end_time"]], date_format)
    if common_adoption:
        treatment_times = parse_dates(diff_df["common_treatment_time"].unique(), date_format)
    elif "treatment_times" in diff_df.columns:
        treatment_times = parse_dates(own["treatment_times"].split(";"), date_format)
    else:
        treatment_times = np.unique(diff_df["g"].to_numpy().astype("datetime64[D]"))
    starts = analysis_periods(start, end, own["freq"], treatment_times)
    warn_after_end(dates, starts, end)
    period = match_dates(dates, starts, end, treatment_times)
    used = period >= 0
    if not used.any():
        raise UndidError("The silo has no observations within the periods of the analysis.")
    data = demean_by_period(y[used], x[used], period[used], len(starts))
    if (data.n == 0).any():
        warn(f"No obs found for: {join(format_dates(starts[data.n == 0], date_format))}")

    # The period from which the silo is treated
    if common_adoption:
        treated_from = int(match_treatment_times(treatment_times, starts)[0])
        if data.n[:treated_from].sum() == 0 or data.n[treated_from:].sum() == 0:
            raise UndidError("The silo needs at least one observation before and one from the treatment time "
                             f"({format_dates([starts[treated_from]], date_format)[0]}).")
        treated_from = starts[treated_from]
    else:
        own = diff_df[diff_df["RI"] == 0].iloc[0]
        treated_from = own["g"].to_datetime64()
    treatment_time = format_dates([treated_from], date_format)[0] if own["treat"] == 1 else "control"

    def count(n):
        # The number of observations, rounded if this was requested
        if not anonymize_weights or n == 0:
            return int(n)
        return max(round(anonymize_size), round(anonymize_size) * round(n / round(anonymize_size)))

    implementation = own["implementation"].split(";")
    size = round(anonymize_size) if anonymize_weights else np.nan
    trends = fill_trends_data(data, x_names, common_adoption, common_adoption or "region" in implementation)
    trends = pd.DataFrame({
        "silo_name": silo_name, "treatment_time": treatment_time, "time": format_dates(starts, date_format),
        "mean_outcome": trends["mean_outcome"], "lambda_covariates": trends["lambda_covariates"],
        "covariates": ";".join(covariates) or "none", "date_format": date_format, "freq": own["freq"],
        "n": [count(n) for n in data.n], "diff_var": trends["diff_var"], "diff_var_covariates": trends["diff_var_covariates"],
        "weights": own["weights"], "anonymize_size": size, "implementation": own["implementation"]})
    if common_adoption or "blended" not in implementation:
        write_csv(trends, trends_path)
        reason = "under common adoption" if common_adoption else 'for implementation "region"'
        print(f"This is the only file needed from this silo {reason}. There is no filled_diff_df_{silo_name}.csv.")
        return StageTwoResult(None, trends)

    diff_df["anonymize_size"] = size
    diff_df = fill_diff_df(data, diff_df, x_names, starts, count).drop(columns=["g", "t", "pre"])
    write_csv(diff_df, diff_path)
    write_csv(trends, trends_path)
    return StageTwoResult(diff_df, trends)


###########################################################################################
# Section 2: The silo's data: missing values, dates and categorical covariates            #
###########################################################################################

def silo_columns(silo_df, time_column, outcome_column, covariates):

    # The outcome (an array), the dates (a Series) and the covariates (a list of (name, Series)), without the rows that
    # have missing values in any of them
    if not isinstance(silo_df, pd.DataFrame):
        raise TypeError("'silo_df' must be a pandas DataFrame.")
    for name, argument in ((time_column, "time_column"), (outcome_column, "outcome_column")):
        if name not in silo_df.columns:
            raise UndidError(f"'{argument}': there is no column {name!r} in the data of the silo.")
    absent = [name for name in covariates if name not in silo_df.columns]
    if absent:
        raise UndidError(f"Could not find the covariates {join(absent)} in the data of the silo. Rename the columns to match the "
                         "empty_diff_df.csv, or set consider_covariates=False.")
    names = [outcome_column, time_column, *covariates]
    columns = [silo_df[name] for name in names]
    if any(isinstance(column, pd.DataFrame) for column in columns):
        raise UndidError("The data of the silo have several columns with the same name.")
    if not types.is_numeric_dtype(columns[0]):
        raise UndidError(f"'outcome_column': the column {outcome_column!r} must be numeric.")

    # Infinite values and empty text count as missing
    infinite, missing, notes = {}, [], []
    for name, column in zip(names, columns):
        absent_here = column.isna().to_numpy()
        blank = 0
        if types.is_float_dtype(column):
            is_infinite = np.isinf(column.to_numpy(dtype=float, na_value=np.nan))
            if is_infinite.any():
                infinite[name] = int(is_infinite.sum())
            absent_here = absent_here | is_infinite
        elif not types.is_numeric_dtype(column) and not types.is_datetime64_any_dtype(column):
            is_blank = np.array([isinstance(value, str) and not value.strip() for value in column], dtype=bool)
            blank = int(is_blank.sum())
            absent_here = absent_here | is_blank
        if absent_here.any():
            notes.append(f"{name}: {absent_here.sum()}" + (f" ({blank} empty)" if blank else ""))
        missing.append(absent_here)
    if infinite:
        warn(f"Infinite values are treated as missing values. Found: {join(f'{n} in {name}' for name, n in infinite.items())}")
    if notes:
        keep = ~np.any(missing, axis=0)
        warn(f"Found missing values in the following columns: {join(notes)}. Dropped {(~keep).sum()} row(s) with missing values. "
             f"{keep.sum()} row(s) remain.")
        if not keep.any():
            raise UndidError("No rows remain after dropping rows with missing values.")
        columns = [column[keep] for column in columns]
    return columns[0].to_numpy(dtype=float), columns[1], list(zip(covariates, columns[2:]))


def factor_covariates(factor, covariates):

    # The covariates named in `factor`
    named = [str(name) for name in as_list(factor)]
    ignored = [name for name in named if name not in covariates]
    if ignored:
        warn(f"The following columns named in 'factor' are not covariates being considered and are ignored: {join(ignored)}")
    return [name for name in named if name in covariates]


def expand_covariates(columns, factors, n):

    # The covariates as a matrix, with one dummy variable for every category but the first of a categorical covariate, and
    # their names. `n` is the number of observations.
    arrays, names, single = [], [], []
    for name, column in columns:
        categorical = isinstance(column.dtype, pd.CategoricalDtype)
        if not categorical and name not in factors and (types.is_numeric_dtype(column) or types.is_bool_dtype(column)):
            arrays.append(column.to_numpy(dtype=float))
            names.append(name)
            continue
        if types.is_datetime64_any_dtype(column) and name not in factors:
            raise UndidError(f"The covariate {name!r} has dates. Covariates must be numbers, booleans or categories.")
        if categorical:
            present = set(column.unique())
            categories = [category for category in column.cat.categories if category in present]
        else:
            categories = sorted(column.unique())
        if len(categories) < 2:
            single.append(name)
        for category in categories[1:]:
            arrays.append((column == category).to_numpy(dtype=float))
            names.append(f"{name}_{label(category)}")
    if single:
        warn(f"The following covariates have only one category in this silo and were dropped: {join(single)}")
    return (np.column_stack(arrays) if arrays else np.zeros((n, 0))), names


def silo_dates(column, name, date_format):

    # The dates of the observations
    if types.is_datetime64_any_dtype(column):
        if column.dt.tz is not None:
            column = column.dt.tz_localize(None)
        return column.to_numpy().astype("datetime64[D]")
    if isinstance(column.dtype, pd.PeriodDtype):
        return column.dt.to_timestamp().to_numpy().astype("datetime64[D]")
    if types.is_numeric_dtype(column):
        years = [label(value) for value in column]
        if not all(re.fullmatch(r"\d{4}", year) for year in years):
            raise UndidError(f"'time_column': the numbers in the column {name!r} must be years with 4 digits.")
        return parse_dates(years, "yyyy")
    values = column.tolist()
    if all(hasattr(value, "year") and hasattr(value, "day") for value in values):
        return np.array([np.datetime64(value, "D") for value in values], dtype="datetime64[D]")
    if not all(isinstance(value, str) for value in values):
        raise UndidError(f"'time_column': the column {name!r} must have dates, strings, or years as numbers.")
    if date_format is None:
        raise UndidError(f"'silo_date_format' must be specified, as the dates in the column {name!r} are strings.")
    return parse_dates(values, check_date_format(date_format, "silo_date_format"))


def warn_after_end(dates, starts, end):

    # Observations that are after the end time but still within the length of the last period may be an oversight
    last = starts[starts <= end].max()
    n = int(((dates > end) & (dates < last + np.diff(starts).max())).sum())
    if n > 0:
        warn(f"{n} observation(s) shortly after the end time ({end}) are not used. If they should be, the end time in the init.csv "
             "has to be later.")


###########################################################################################
# Section 3: Filling the CSV files                                                        #
###########################################################################################

def fill_diff_df(data, diff_df, x_names, starts, count):

    # The difference between the two periods of every row, without and with covariates, its variance, and its numbers of
    # observations
    pre, post = (np.searchsorted(starts, diff_df[name].to_numpy().astype("datetime64[D]")) for name in ("pre", "t"))
    known = np.isin(diff_df[["pre", "t"]].to_numpy().astype("datetime64[D]"), starts)
    if not known.all():
        raise UndidError("The diff_times in the empty_diff_df.csv are not periods of the analysis. Create the file again with "
                         "create_diff_df().")
    weights = diff_df["weights"].iloc[0]
    plain = without_covariates(data)
    collinear = [[] for _ in x_names]

    # Rows with the same pair of periods have the same difference
    results = {}
    for a, b, times in zip(pre, post, diff_df["diff_times"]):
        if (a, b) in results or data.n[a] == 0 or data.n[b] == 0:
            continue
        difference = two_period_difference(plain, a, b)
        adjusted = two_period_difference(data, a, b) if x_names else None
        for j in adjusted.collinear if x_names else []:
            collinear[j].append(times)
        results[a, b] = (difference.estimate, difference.variance,
                         adjusted.estimate if x_names else np.nan, adjusted.variance if x_names else np.nan,
                         count(data.n[a] + data.n[b]) if weights in ("diff", "both") else np.nan,
                         count(data.n[b]) if weights in ("att", "both") else np.nan)
    columns = ["diff_estimate", "diff_var", "diff_estimate_covariates", "diff_var_covariates", "n", "n_t"]
    diff_df[columns] = np.array([results.get(pair, (np.nan,) * 6) for pair in zip(pre, post)], dtype=float)
    warn_collinear(x_names, collinear, "blended")
    return diff_df


def fill_trends_data(data, x_names, common_adoption, warn_dropped):

    # The estimates in the trends data: one row per period
    n_periods = len(data.n)
    nothing = np.full(n_periods, np.nan)
    trends = {"mean_outcome": data.y_mean, "lambda_covariates": nothing, "diff_var": nothing, "diff_var_covariates": nothing}
    if x_names:
        trends["lambda_covariates"], dropped = time_effects(data)
        if warn_dropped:
            warn_collinear(x_names, [[""] if j in dropped else [] for j in range(len(x_names))], "region")

    # With two silos and two periods, the standard error of the ATT under common adoption comes from the variances of the
    # silos' differences
    observed = np.flatnonzero(data.n > 0)
    if common_adoption and len(observed) == 2:
        trends["diff_var"] = np.full(n_periods, two_period_difference(without_covariates(data), *observed).variance)
        if x_names:
            trends["diff_var_covariates"] = np.full(n_periods, two_period_difference(data, *observed).variance)
    return trends
