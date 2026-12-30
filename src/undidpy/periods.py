###########################################################################################
# periods.py: dates and periods                                                           #
#                                                                                         #
#   Section 1: Date formats                                                               #
#   Section 2: The periods of the analysis                                                #
#                                                                                         #
# Dates are numpy arrays of dtype datetime64[D]; NaT stands for no date.                  #
###########################################################################################

import re
from datetime import datetime

import numpy as np

from ._messages import UndidError, check_option, join

###########################################################################################
# Section 1: Date formats                                                                 #
###########################################################################################

# The date formats of the CSV files, with the format codes that Python uses for them
DATE_FORMATS = {"yyyy/mm/dd": "%Y/%m/%d", "yyyy-mm-dd": "%Y-%m-%d", "yyyymmdd": "%Y%m%d",
                "yyyy/dd/mm": "%Y/%d/%m", "yyyy-dd-mm": "%Y-%d-%m", "yyyyddmm": "%Y%d%m",
                "dd/mm/yyyy": "%d/%m/%Y", "dd-mm-yyyy": "%d-%m-%Y", "ddmmyyyy": "%d%m%Y",
                "mm/dd/yyyy": "%m/%d/%Y", "mm-dd-yyyy": "%m-%d-%Y", "mmddyyyy": "%m%d%Y",
                "mm/yyyy": "%m/%Y", "mm-yyyy": "%m-%Y", "mmyyyy": "%m%Y",
                "yyyy": "%Y", "ddmonyyyy": None, "yyyym00": None}

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def undid_date_formats():
    """The date formats that the package reads, with an example of each.

    Returns
    -------
    dict
        The names of the formats and August 25, 1990 written in each of them.
    """
    example = np.array(["1990-08-25"], dtype="datetime64[D]")
    return {name: format_dates(example, name)[0] for name in DATE_FORMATS}


def check_date_format(date_format, name):

    # The name of a date format. Python's format codes, such as %Y-%m-%d, are accepted as well.
    for general, codes in DATE_FORMATS.items():
        if codes is not None and date_format == codes:
            return general
    return check_option(date_format, name, list(DATE_FORMATS))


def parse_date(text, date_format):

    # One date. Months and years stand for their first day.
    if date_format == "yyyym00":
        found = re.fullmatch(r"(\d{4})m(\d{1,2})", text.lower())
        return datetime(int(found[1]), int(found[2]), 1)
    if date_format == "ddmonyyyy":
        found = re.fullmatch(r"(\d{1,2})([a-z]{3})(\d{4})", text.lower())
        return datetime(int(found[3]), MONTHS.index(found[2]) + 1, int(found[1]))
    return datetime.strptime(text, DATE_FORMATS[date_format])


def parse_dates(strings, date_format):

    # Several dates. Every distinct string is parsed once.
    dates = {}
    for text in dict.fromkeys(strings):
        try:
            dates[text] = np.datetime64(parse_date(text.strip(), date_format), "D")
        except (ValueError, TypeError):
            raise UndidError(f"The date {text!r} does not match the date format {date_format!r}.") from None
    return np.array([dates[text] for text in strings], dtype="datetime64[D]")


def format_dates(dates, date_format):

    # Dates as a list of strings, "NA" for no date
    def text(date):
        if date is None:
            return "NA"
        if date_format == "yyyym00":
            return f"{date.year}m{date.month}"
        if date_format == "ddmonyyyy":
            return f"{date.day:02d}{MONTHS[date.month - 1]}{date.year}"
        return date.strftime(DATE_FORMATS[date_format])

    return [text(date) for date in np.asarray(dates, dtype="datetime64[D]").tolist()]


###########################################################################################
# Section 2: The periods of the analysis                                                  #
#                                                                                         #
# The periods start at the start time and follow each other in steps of `freq`. A         #
# treatment time belongs to the first period that starts at or after it. An observation   #
# belongs to the last period that starts at or before its date, unless a treatment time   #
# falls between the start of that period and its date: it then belongs to the next        #
# period. No period therefore mixes observations from before and after a treatment time.  #
# These are the rules of the didint packages, so that both give the same periods.         #
###########################################################################################

DAY, MONTH = np.timedelta64(1, "D"), np.timedelta64(1, "M")


def parse_freq(freq):

    # A frequency such as "2 years" as a number and a unit
    try:
        value, unit = freq.split()
        return int(value), unit.rstrip("s")
    except (AttributeError, ValueError):
        raise UndidError(f"The frequency {freq!r} is not recognized.") from None


def is_month_end(dates):

    # Are the dates the last days of their months?
    return (dates + DAY).astype("datetime64[M]") != dates.astype("datetime64[M]")


def period_grid(start, value, unit, end, month_ends):

    # Dates from `start` to `end` in steps of `value` units. A step of months or years that lands
    # on a day that the month does not have goes to its last day. With `month_ends` it always goes
    # to the last day of the month.
    if unit in ("day", "week"):
        return np.arange(start, end + DAY, value * (7 if unit == "week" else 1) * DAY)
    first = start.astype("datetime64[M]")
    months = np.arange(first, end.astype("datetime64[M]") + MONTH, value * (12 if unit == "year" else 1) * MONTH)
    first_days = months.astype("datetime64[D]")
    last_days = (months + MONTH).astype("datetime64[D]") - DAY
    day = 31 * DAY if month_ends else start - first.astype("datetime64[D]")
    grid = np.minimum(first_days + day, last_days)
    return grid[grid <= end]


def analysis_periods(start, end, freq, treatment_times):

    # The start dates of the periods from `start` to `end`. A treatment time after the start of the
    # last period adds one more period, for the observations from the treatment time on.
    value, unit = parse_freq(freq)
    month_ends = bool(is_month_end(np.array([start, end, *treatment_times], dtype="datetime64[D]")).all())
    longest = value * {"day": 1, "week": 7, "month": 31, "year": 366}[unit] * DAY
    grid = period_grid(start, value, unit, end + longest, month_ends)
    n = int((grid <= end).sum())
    if n < 2:
        raise UndidError(f"There is only one period of {value} {unit}{'s' if value > 1 else ''} between {start} and {end}.")
    extra = any(time > grid[n - 1] for time in treatment_times)
    return grid[:n + extra]


def match_treatment_times(treatment_times, starts):

    # The number of the period that every treatment time belongs to
    return np.searchsorted(starts, treatment_times, side="left")


def match_dates(dates, starts, end, treatment_times):

    # The number of the period that every date belongs to, or -1 for dates before the first period
    # or after `end`
    position = np.searchsorted(starts, dates, side="right") - 1
    for i in range(len(starts) - 1):
        between = [time for time in treatment_times if starts[i] < time < starts[i + 1]]
        if between:
            position[(position == i) & (dates >= min(between))] += 1
    position[dates > end] = -1
    return position


FREQUENCIES = {"yearly": "year", "year": "year", "years": "year", "annual": "year", "annually": "year",
               "monthly": "month", "month": "month", "months": "month", "weekly": "week", "week": "week",
               "weeks": "week", "daily": "day", "day": "day", "days": "day"}


def freq_text(freq, freq_multiplier):

    # The length of a period as it is written to the CSV files, such as "1 year" or "2 years"
    unit = FREQUENCIES.get(freq.strip().lower()) if isinstance(freq, str) else None
    if unit is None:
        raise UndidError(f"'freq' must be one of: {join(['year', 'month', 'week', 'day'])}.")
    if freq_multiplier is None:
        return f"1 {unit}"
    if isinstance(freq_multiplier, bool) or freq_multiplier != int(freq_multiplier) or freq_multiplier < 1:
        raise UndidError("'freq_multiplier' must be a positive integer.")
    return f"{int(freq_multiplier)} {unit}s"
