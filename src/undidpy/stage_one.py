###########################################################################################
# stage_one.py: the CSV files that the silos receive                                      #
#                                                                                         #
#   Section 1: create_init_csv()                                                          #
#   Section 2: create_diff_df()                                                           #
###########################################################################################

import re

import numpy as np
import pandas as pd

from ._messages import UndidError, as_list, check_option, join, label, warn
from .csv_files import output_path, read_csv, write_csv
from .periods import analysis_periods, check_date_format, format_dates, freq_text, match_treatment_times, parse_dates

INIT_COLUMNS = ["silo_name", "start_time", "end_time", "treatment_time"]
WEIGHTS = ("none", "diff", "att", "both")

###########################################################################################
# Section 1: create_init_csv()                                                            #
###########################################################################################

def create_init_csv(silo_names, start_times, end_times, treatment_times, covariates=None, filename="init.csv", filepath=None):
    """Create the ``init.csv``, which lists the silos with their start, end and treatment times.

    Parameters
    ----------
    silo_names : list
        The names of the silos.
    start_times, end_times : str, int or list
        When the analysis starts and ends: one value for all silos (or a list with the same value for every silo).
    treatment_times : list
        The treatment time of every silo, in the order of `silo_names`. Use ``"control"`` for silos that are never
        treated.
    covariates : str or list of str, optional
        The names of the covariates.
    filename : str, default "init.csv"
        The name of the CSV file.
    filepath : str, optional
        The folder to save it in. Defaults to a temporary folder.

    Returns
    -------
    pandas.DataFrame
        The contents of the CSV file.

    Notes
    -----
    All dates must be written in the same date format. `undid_date_formats` lists the formats.

    Examples
    --------
    >>> create_init_csv(["71", "58", "73", "46"], 1989, 2000, [1991, 1993, "control", "control"],
    ...                 covariates=["asian", "black", "male"])
    """
    path = output_path(filepath, filename)
    silos = [label(name) for name in as_list(silo_names)]
    treatments = [label(time).lower() for time in as_list(treatment_times)]
    starts, ends = ([label(time) for time in as_list(times)] for times in (start_times, end_times))
    starts, ends = (times * len(silos) if len(times) == 1 else times for times in (starts, ends))
    if not len(silos) == len(treatments) == len(starts) == len(ends):
        raise UndidError(f"'silo_names' and 'treatment_times' must have the same length ({len(silos)} and {len(treatments)}), and "
                         "'start_times' and 'end_times' either one value or as many as 'silo_names'.")
    init = pd.DataFrame({"silo_name": silos, "start_time": starts, "end_time": ends, "treatment_time": treatments})
    covariates = [str(name) for name in as_list(covariates)]
    if covariates:
        init["covariates"] = ";".join(covariates)
    check_init(init)
    write_csv(init, path)
    return init


def check_init(init):

    # The checks of the init.csv
    absent = [name for name in INIT_COLUMNS if name not in init.columns]
    if absent:
        raise UndidError(f"The init.csv must have the columns {join(INIT_COLUMNS)}. Not found: {join(absent)}.")
    if len(init) < 2:
        raise UndidError("There must be at least two silos.")
    if (init[INIT_COLUMNS] == "").any(axis=None):
        raise UndidError("There are missing values in the names or the times of the silos.")
    repeated = init["silo_name"][init["silo_name"].duplicated()].unique()
    if len(repeated) > 0:
        raise UndidError(f"The following silos are listed more than once: {join(repeated)}")
    for name in ("start_time", "end_time"):
        if init[name].nunique() > 1:
            raise UndidError(f"The {name} must be the same for all silos.")
    control = init["treatment_time"] == "control"
    if not control.any():
        raise UndidError('At least one treatment time must be "control".')
    if control.all():
        raise UndidError('At least one treatment time must be a date instead of "control".')

    slashes = [name for name in init["silo_name"] if "/" in name or "\\" in name]
    if slashes:
        raise UndidError(f"The following silo names have a slash: {join(slashes)}. The names are used as file names, so they cannot "
                         "contain / or \\.")

    # Dates in the same format have the same separators. Days and months can have one or two digits, such as 1/1/2000.
    dates = [init["start_time"].iloc[0], init["end_time"].iloc[0], *init["treatment_time"][~control]]
    patterns = {re.sub(r"[A-Za-z]", "a", re.sub(r"\d", "0", re.sub(r"(?<!\d)\d{1,2}(?!\d)", "0", date))) for date in dates}
    if len(patterns) > 1:
        raise UndidError("All dates must be written in the same date format.")


def covariate_list(text):

    # The covariates in an init.csv, which can be separated by semicolons or by commas, as "a;b"
    names = [name.strip() for name in text.split(";" if ";" in text else ",")]
    return ";".join(name for name in names if name)


###########################################################################################
# Section 2: create_diff_df()                                                             #
###########################################################################################

def create_diff_df(init_filepath, date_format, freq, covariates=None, freq_multiplier=None, weights="both",
                   filename="empty_diff_df.csv", filepath=None, implementation="blended"):
    """Create the ``empty_diff_df.csv``, which tells the silos what to compute. It is sent to every silo.

    Parameters
    ----------
    init_filepath : str
        The path of the ``init.csv``.
    date_format : str
        The format of the dates in the ``init.csv``, such as ``"yyyy"``. `undid_date_formats` lists the formats.
    freq : {"year", "month", "week", "day"}
        The length of a period.
    covariates : str or list of str, optional
        The names of the covariates. Defaults to those in the column ``covariates`` of the ``init.csv``, separated by semicolons.
    freq_multiplier : int, optional
        The number of years, months, weeks or days in a period, if it is more than one. For example,
        ``freq="year", freq_multiplier=2`` gives periods of two years.
    weights : {"both", "diff", "att", "none"}, default "both"
        The weights that `undid_stage_three` uses by default. ``"diff"`` weights the control silos of each ATT(r,t) by
        their numbers of observations, ``"att"`` weights the ATT(r,t)'s by the numbers of treated observations, and
        ``"both"`` does both.
    filename : str, default "empty_diff_df.csv"
        The name of the CSV file.
    filepath : str, optional
        The folder to save it in. Defaults to a temporary folder.
    implementation : {"blended", "region", "both"}, default "blended"
        How the covariates enter under staggered adoption (see Notes).

    Returns
    -------
    pandas.DataFrame
        The contents of the CSV file.

    Notes
    -----
    **Implementation.** With ``"blended"``, every silo estimates the effects of the covariates separately for every pair
    of periods. With ``"region"``, every silo estimates one effect per covariate from all of its periods. The results are
    then the same as those of ``ccc="region"`` in the didintpy package, and the silos only create trends data CSV files.
    With ``"both"``, the silos compute both, and the choice is made in `undid_stage_three`. Without covariates, and under
    common adoption, all of them give the same results.

    **Periods.** The periods start at the start time. If a treatment time falls inside a period, the observations from the
    treatment time on belong to the next period, which is then the first treated period. Observations after the end time are
    not used. A year such as 2000 stands for January 1 of that year, so if the silos have daily dates, write the end time
    with a day, such as 2000-12-31.

    Silos that are treated at or before the start time are left out, and silos that are treated after the end time are used
    as controls, both with a warning.

    Examples
    --------
    >>> create_diff_df("init.csv", date_format="yyyy", freq="year")
    """
    path = output_path(filepath, filename)
    date_format = check_date_format(date_format, "date_format")
    weights = check_option(weights, "weights", WEIGHTS)
    implementation = parse_implementation(implementation)
    freq = freq_text(freq, freq_multiplier)

    init = read_csv(init_filepath)
    if "treatment_time" in init.columns:
        init["treatment_time"] = init["treatment_time"].str.lower()
    check_init(init)
    start, end = parse_dates([init["start_time"].iloc[0], init["end_time"].iloc[0]], date_format)
    if start >= end:
        raise UndidError("The start time must be earlier than the end time.")
    init["treated"] = init["treatment_time"] != "control"
    treatment = np.full(len(init), np.datetime64("NaT", "D"))
    treatment[init["treated"]] = parse_dates(init["treatment_time"][init["treated"]], date_format)
    init["treatment"] = treatment
    init = check_treatment_times(init, start, end)

    # The periods, and the period from which every silo is treated
    treated = init["treated"].to_numpy()
    treatment = init["treatment"].to_numpy().astype("datetime64[D]")
    starts = analysis_periods(start, end, freq, treatment[treated])
    g = np.full(len(init), -1)
    g[treated] = match_treatment_times(treatment[treated], starts)
    warn_shared_period(init["silo_name"].to_numpy(), treatment, g)

    if covariates is None:
        covariates = covariate_list(init["covariates"].iloc[0]) if "covariates" in init.columns else ""
    else:
        covariates = ";".join(str(name) for name in as_list(covariates))
    shared = {"start_time": init["start_time"].iloc[0], "end_time": init["end_time"].iloc[0], "weights": weights,
              "diff_estimate": np.nan, "diff_var": np.nan, "diff_estimate_covariates": np.nan, "diff_var_covariates": np.nan,
              "covariates": "none" if covariates in ("", "NA") else covariates, "date_format": date_format, "freq": freq,
              "n": np.nan, "n_t": np.nan, "anonymize_size": np.nan}
    shared["start_time"], shared["end_time"] = format_dates([start, end], date_format)
    if len(np.unique(g[treated])) == 1:
        # Under common adoption, every treated silo is treated in the same period
        table = pd.DataFrame({"silo_name": init["silo_name"], "treat": treated.astype(int),
                              "common_treatment_time": format_dates([treatment[treated].min()], date_format)[0], **shared})
    else:
        table = staggered_rows(init["silo_name"].tolist(), g, format_dates(starts, date_format)).assign(**shared)
        table["treatment_times"] = ";".join(format_dates(np.unique(treatment[treated]), date_format))
    table["implementation"] = implementation
    write_csv(table, path)
    return table.reset_index(drop=True)


def parse_implementation(implementation):

    # The implementations as they are written to the CSV file, separated by semicolons
    chosen = [name.strip().lower() if isinstance(name, str) else name for name in as_list(implementation)]
    if chosen in (["both"], ["all"]):
        chosen = ["blended", "region"]
    if not chosen or any(name not in ("blended", "region") for name in chosen):
        raise UndidError('\'implementation\' must be "blended", "region", or "both".')
    return ";".join(dict.fromkeys(chosen))


def check_treatment_times(init, start, end):

    # Silos that are treated from the start are left out, and silos that are treated after the end are controls
    always = init["treated"] & (init["treatment"] <= start)
    if always.any():
        warn(f"The following silos are treated at or before the start time ({init['start_time'].iloc[0]}), so they have no period "
             f"before treatment and cannot serve as controls. They are left out: {join(init['silo_name'][always])}")
        init = init[~always].copy()
    later = init["treated"] & (init["treatment"] > end)
    if later.any():
        warn(f"The following silos are treated after the end time ({init['end_time'].iloc[0]}), so they are used as controls: "
             f"{join(init['silo_name'][later])}")
        init.loc[later, "treated"] = False
    if not init["treated"].any():
        raise UndidError("No silo is treated between the start time and the end time.")
    return init


def warn_shared_period(silos, treatment, g):

    # Warn if two silos are treated at different times within the same period
    later = [silos[i] for i in range(len(silos)) if g[i] >= 0 and treatment[i] > treatment[g == g[i]].min()]
    if later:
        warn("THE ESTIMATES MAY BE BIASED: the following silos are treated later than another silo within the same period, so their "
             f"observations from between the two treatment times count as treated: {join(later)}. Use a shorter period length "
             "('freq') that keeps these treatment times apart.")


def staggered_rows(silos, g, starts):

    # Every silo needs the change in its outcome between every period t from a treatment time g on and the period before g.
    # The rows with RI = 1 are differences of treated silos for the treatment times of other silos. They are used for the
    # randomization inference and, with `notyet`, for the silo's part as a control. `starts` has the periods as text.
    def rows(silo, period, treat, ri):
        return [(silo, starts[period], treat, f"{starts[t]};{starts[period - 1]}", f"{starts[period]};{starts[t]}", ri)
                for t in range(period, len(starts))]

    treatment_periods = sorted({period for period in g if period >= 0})
    own = [row for period in treatment_periods for silo, own_g in zip(silos, g) if own_g in (period, -1)
           for row in rows(silo, period, 1 if own_g == period else 0, 0)]
    other = [row for silo, own_g in zip(silos, g) if own_g >= 0
             for period in treatment_periods if period != own_g for row in rows(silo, period, -1, 1)]
    return pd.DataFrame(own + other, columns=["silo_name", "gvar", "treat", "diff_times", "gt", "RI"])
