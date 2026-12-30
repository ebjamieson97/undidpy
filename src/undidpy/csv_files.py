###########################################################################################
# csv_files.py: reading and writing the CSV files that the stages exchange. They have the #
# same columns as those of the R package undidR and of the Stata package undid, so the    #
# silos of one analysis can use different languages.                                      #
###########################################################################################

import csv
import os
import tempfile

import numpy as np
import pandas as pd

from ._messages import UndidError, join
from .periods import parse_dates

SHARED_COLUMNS = ["silo_name", "treat", "start_time", "end_time", "weights", "diff_estimate", "diff_var",
                  "diff_estimate_covariates", "diff_var_covariates", "covariates", "date_format", "freq", "n", "n_t",
                  "anonymize_size"]
STAGGERED_COLUMNS = ["gvar", "diff_times", "gt", "RI"]
TRENDS_COLUMNS = ["silo_name", "treatment_time", "time", "mean_outcome", "covariates", "date_format", "freq", "n"]

# How missing values are written: by R and this package, and by Julia
MISSING = ("NA", "missing", "NaN", "")


def output_path(folder, filename):

    # The path of a CSV file that is about to be written. The default folder is the temporary one of the system.
    if not isinstance(filename, str) or not filename.endswith(".csv"):
        raise UndidError("The filename must be a string that ends in .csv.")
    folder = tempfile.gettempdir() if folder is None else os.fspath(folder)
    if not os.path.isdir(folder):
        raise UndidError(f"The folder {folder} does not exist.")
    return os.path.join(folder, filename)


def write_csv(table, path):

    # Write a table. Missing values are written as NA.
    def text(value):
        if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
            return "NA"
        if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return str(value)

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(table.columns)
        for row in table.itertuples(index=False):
            writer.writerow([text(value) for value in row])
    print(f"{os.path.basename(path)} saved to: {path}")


def read_csv(path):

    # Read a CSV file with every value as text
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise UndidError(f"The file {path} could not be found.")
    try:
        with open(path, encoding="utf-8-sig") as file:
            header = file.readline()
        if ";" in header and "," not in header:
            raise UndidError(f"The file {path} has semicolons between the values instead of commas. Save it as a CSV file with commas.")
        table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except UnicodeDecodeError:
        raise UndidError(f"The file {path} is not saved as UTF-8, so its accents cannot be read. In Excel, save it as "
                         '"CSV UTF-8".') from None
    except (ValueError, pd.errors.ParserError) as error:
        raise UndidError(f"The file {path} could not be read: {error}") from None
    table = table.apply(lambda column: column.str.strip())

    # Spreadsheet programs can add empty rows
    return table[(table != "").any(axis=1)].reset_index(drop=True)


def numbers(column):

    # A column of text as numbers, NaN for missing values
    def number(text):
        try:
            return np.nan if text in MISSING else float(text)
        except ValueError:
            raise UndidError(f"The column {column.name} has a value that is not a number: {text!r}") from None

    return np.array([number(text) for text in column], dtype=float)


def read_diff_df(path):

    # Read an empty or a filled diff_df. The dates of the periods are added as the columns `g`, `t` and `pre`,
    # except for common adoption, where the files have the column `common_treatment_time` instead.
    table = read_csv(path)
    common = "common_treatment_time" in table.columns
    absent = [name for name in SHARED_COLUMNS + ([] if common else STAGGERED_COLUMNS) if name not in table.columns]
    if absent:
        raise UndidError(f"{path} is not a diff_df CSV file: it has no column {join(absent)}.")
    if len(table) == 0:
        raise UndidError(f"{path} has no rows.")
    table["treat"] = numbers(table["treat"]).astype(int)
    if "implementation" not in table.columns:
        table["implementation"] = "blended"
    for name in ("diff_estimate", "diff_var", "diff_estimate_covariates", "diff_var_covariates", "n", "n_t", "anonymize_size"):
        table[name] = numbers(table[name])
    if not common:
        date_format = table["date_format"].iloc[0]
        table["RI"] = numbers(table["RI"]).astype(int)
        table["g"] = parse_dates(table["gvar"], date_format)
        table["t"] = parse_dates([text.split(";")[0] for text in table["diff_times"]], date_format)
        table["pre"] = parse_dates([text.split(";")[-1] for text in table["diff_times"]], date_format)
    return table


def files_in(folder, prefix):

    # The CSV files in a folder whose names start with `prefix`
    folder = os.fspath(folder)
    if not os.path.isdir(folder):
        raise UndidError(f"The folder {folder} does not exist.")
    return [os.path.join(folder, name) for name in sorted(os.listdir(folder)) if name.startswith(prefix) and name.endswith(".csv")]


def check_repeated_silos(tables, paths):

    # A silo in more than one of the files that are combined, such as a file and a second download of it, is an error
    files = {}
    for table, path in zip(tables, paths):
        for silo in table["silo_name"].unique():
            files.setdefault(silo, []).append(os.path.basename(path))
    for silo, names in files.items():
        if len(names) > 1:
            raise UndidError(f"The silo {silo} is in more than one CSV file: {join(names)}. Keep only one of them in the folder.")


def combine_diff_data(folder):

    # All filled diff_df files in a folder as one table, or None if there are none. Files for common adoption, which
    # earlier versions of the R and Stata packages wrote, are left out.
    paths = files_in(folder, "filled_diff_df_")
    tables = [read_diff_df(path) for path in paths]
    staggered = ["common_treatment_time" not in table.columns for table in tables]
    tables, paths = ([item for item, keep in zip(items, staggered) if keep] for items in (tables, paths))
    check_repeated_silos(tables, paths)
    return pd.concat(tables, ignore_index=True) if tables else None


def combine_trends_data(folder, covariates):

    # All trends data files in a folder as one table, or None if there are none
    paths = files_in(folder, "trends_data_")
    if not paths:
        return None
    tables = [read_csv(path) for path in paths]
    for table, path in zip(tables, paths):
        absent = [name for name in TRENDS_COLUMNS if name not in table.columns]
        if absent:
            raise UndidError(f"{path} is not a trends data CSV file: it has no column {join(absent)}.")
    check_repeated_silos(tables, paths)
    trends = pd.concat(tables, ignore_index=True).fillna("NA")
    date_format = trends["date_format"].iloc[0]
    trends["time_label"] = trends["time"]
    trends["time"] = parse_dates(trends["time"], date_format)
    treated = (trends["treatment_time"].str.lower() != "control").to_numpy()
    treatment = np.full(len(trends), np.datetime64("NaT", "D"))
    treatment[treated] = parse_dates(trends.loc[treated, "treatment_time"], date_format)
    trends["treatment_date"] = treatment
    for name in ("n", "mean_outcome", "lambda_covariates", "mean_outcome_residualized", "diff_var", "diff_var_covariates"):
        if name in trends.columns:
            trends[name] = numbers(trends[name])

    # `y`: the silos' time effects, and `var`: the variance of the difference between two periods.
    # Files from earlier versions only have `mean_outcome_residualized`, which is only used in plots.
    y = "mean_outcome"
    if covariates:
        y = "lambda_covariates" if "lambda_covariates" in trends.columns else "mean_outcome_residualized"
    trends["y"] = trends[y]
    var = "diff_var_covariates" if covariates else "diff_var"
    trends["var"] = trends[var] if var in trends.columns else np.nan

    # The number of the period, and of periods since treatment
    starts = np.unique(trends["time"].to_numpy())
    trends["period"] = np.searchsorted(starts, trends["time"].to_numpy())
    first = np.full(len(trends), np.nan)
    first[treated] = np.searchsorted(starts, treatment[treated])
    trends["time_since_treatment"] = trends["period"] - first
    return trends
