###########################################################################################
# plots.py: the plots of an UndidResult                                                   #
#                                                                                         #
#   Section 1: draw(), which checks the arguments and picks the plot                      #
#   Section 2: The numbers behind the plots                                               #
#   Section 3: Drawing them with Matplotlib                                               #
###########################################################################################

import math
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from ._messages import UndidError, as_list, check_flag, check_option, join, label, warn
from .inference import mean_estimate

# Colours of the treated silos, in a fixed order, of the control silos, and of text, axes and grid
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948",
                 "#8c5a2b", "#12a5c9", "#9a9c00", "#a23b8f", "#0d366b", "#7ac74f", "#7b1f1f", "#00695c"]
SERIES_LINESTYLES = ["-", "--", "-."]
CONTROL_COLOR, CONTROL_AVERAGE_COLOR, ESTIMATE_COLOR, INTERVAL_COLOR = "#b9b8b0", "#52514e", "#1f1f1d", "#87ceeb"
TREATMENT_LINE = {"color": "#1f1f1d", "linestyle": "--", "linewidth": 0.9, "zorder": 1}
THEME = {"figure.facecolor": "white", "savefig.facecolor": "white", "axes.facecolor": "white", "font.size": 9.5,
         "axes.edgecolor": "#898781", "axes.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 9.5,
         "axes.grid": True, "grid.color": "#e6e5df", "grid.linewidth": 0.8, "grid.linestyle": "-",
         "xtick.color": "#898781", "ytick.color": "#898781", "xtick.labelcolor": "#52514e", "ytick.labelcolor": "#52514e",
         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "legend.frameon": False}

# The most dates written along the horizontal axis of a figure
MAX_DATES = 12

###########################################################################################
# Section 1: draw()                                                                       #
###########################################################################################

def draw(result, plot_type="conditional", treated_silos=None, controls="average", weights=None, event_window=None, ci=0.95,
         groupmin=3, size=None, title=None):

    # The plots of UndidResult.plot(), where the arguments are documented
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError('The plots need Matplotlib: pip install "undidpy[plot]"') from error
    plot_type = check_option(plot_type, "plot_type", ("conditional", "conditional2", "event"))
    controls = check_option(controls, "controls", ("average", "separate"))
    if isinstance(ci, bool) or not isinstance(ci, (int, float)) or not 0 <= ci < 1:
        raise UndidError("'ci' must be a number from 0 (no confidence intervals) to below 1.")
    if weights is None:
        weights = result.specs.weights in (("diff", "both") if plot_type == "conditional2" else ("diff", "att", "both"))
    check_flag(weights, "weights")
    if result.trends is None:
        raise UndidError("The plots need the trends data CSV files.")

    trends = result.trends[result.trends["y"].notna()]
    treated = trends.loc[trends["treatment_date"].notna(), ["silo_name", "treatment_date", "treatment_time"]]
    treated = treated.drop_duplicates("silo_name").sort_values(["treatment_date", "silo_name"], kind="stable")
    shown = treated
    if treated_silos is not None:
        names = [label(name) for name in as_list(treated_silos)]
        unknown = [name for name in names if name not in set(treated["silo_name"])]
        if unknown:
            raise UndidError(f"The following are not treated silos in the data: {join(unknown)}")
        shown = treated[treated["silo_name"].isin(names)]

    outcome = "mean outcome" + (" (covariate-adjusted)" if result.specs.covariates else "")
    with plt.rc_context(THEME):
        if plot_type == "conditional":
            return draw_conditional(plt, trends, treated, shown, outcome, size, title)
        if plot_type == "event":
            estimates = event_study(trends, shown, weights, result.specs.hc, event_window, ci, groupmin)
            return draw_event(plt, estimates, outcome, ci, size, title)
        if result.specs.adoption == "common":
            raise UndidError('plot_type="conditional2" is only available for staggered adoption. The ATT under common adoption is '
                             "not a comparison with the period before treatment.")
        return draw_changes(plt, trends, shown, result.specs.notyet, weights, controls, outcome, size, title)


###########################################################################################
# Section 2: The numbers behind the plots                                                 #
###########################################################################################

class Changes(NamedTuple):
    """The changes since the period before treatment, for a treated silo and its control silos."""

    g: int                  # the first treated period
    treated: np.ndarray     # one value for each period
    controls: np.ndarray    # period by control silo, NaN where a silo is not a control
    average: np.ndarray     # the average change of the controls


def changes_since_treatment(trends, silo, notyet, weights):

    # The control silos are those of undid_stage_three()
    periods = np.arange(trends["period"].max() + 1)
    y, n = (trends.pivot(index="period", columns="silo_name", values=name).reindex(periods) for name in ("y", "n"))
    starts = (trends["period"] - trends["time_since_treatment"]).groupby(trends["silo_name"]).first().reindex(y.columns).to_numpy()
    own = y.columns.get_loc(silo)
    g = int(starts[own])
    y, n = y.to_numpy(dtype=float), n.to_numpy(dtype=float) if weights else np.ones(y.shape)
    change = y - y[g - 1]

    # Controls: never-treated silos and, with `notyet`, silos that are treated later than both this silo and the period
    is_control = np.isnan(starts) | (notyet & (starts > np.maximum(periods, g)[:, None]))
    controls = np.where(is_control, change, np.nan)
    w = np.where(np.isnan(controls), np.nan, n + n[g - 1])
    with np.errstate(invalid="ignore"):
        average = np.nansum(w * controls, axis=1) / np.nansum(w, axis=1)
    return Changes(g, change[:, own], controls[:, ~np.isnan(controls).all(axis=0)], average)


def event_study(trends, shown, weights, hc, event_window, ci, groupmin):

    # The mean of the treated silos in every period relative to treatment, with its confidence interval
    treated = trends[trends["silo_name"].isin(shown["silo_name"])]
    if event_window is not None:
        if isinstance(event_window, str) or not hasattr(event_window, "__len__") or len(event_window) != 2:
            raise UndidError("'event_window' must have two numbers, such as (-5, 5).")
        treated = treated[treated["time_since_treatment"].between(*event_window)]
        if len(treated) == 0:
            raise UndidError("No observations within the 'event_window'.")
    if weights and trends["n"].isna().all():
        warn("The trends data CSV files have no numbers of observations 'n'. Setting weights=False.")
        weights = False
    if weights:
        treated = treated[treated["n"].notna()]
    rows = []
    for event_time, group in treated.groupby("time_since_treatment"):
        att, se, _ = mean_estimate(group["y"].to_numpy(), group["n"].to_numpy() if weights else np.ones(len(group)), hc)
        margin = np.nan
        if ci > 0 and len(group) >= max(groupmin, 2):
            margin = stats.t.ppf((1 + ci) / 2, len(group) - 1) * se
        rows.append((int(event_time), att, se, att - margin, att + margin, len(group)))
    return pd.DataFrame(rows, columns=["time_since_treatment", "y", "se", "ci_lower", "ci_upper", "n_silos"])


###########################################################################################
# Section 3: Drawing them with Matplotlib                                                 #
###########################################################################################

def date_axis(axes, trends, n_dates=MAX_DATES):

    # The periods as the labels of the horizontal axis, leaving some out if there are many
    dates = trends[["period", "time_label"]].drop_duplicates("period").sort_values("period")
    every = math.ceil(len(dates) / n_dates)
    axes.set_xticks(dates["period"].to_numpy()[::every], dates["time_label"].tolist()[::every])
    if dates["time_label"].str.len().max() > 5:
        axes.tick_params(axis="x", labelrotation=30)
        for tick in axes.get_xticklabels():
            tick.set_horizontalalignment("right")


def finish(figure, handles, title):

    # The title above the panels, and the legend below them
    figure.suptitle(title, fontsize=11.5, fontweight="bold")
    longest = max(len(handle.get_label()) for handle in handles)
    columns = max(1, min(len(handles), int(figure.get_figwidth() / (0.55 + 0.075 * longest))))
    figure.legend(handles=handles, loc="outside lower center", ncols=columns)
    return figure


def draw_conditional(plt, trends, treated, shown, outcome, size, title):

    # One line for each silo: the treated silos in colour, the control silos in grey
    figure, axes = plt.subplots(figsize=size or (8, 5), layout="constrained")
    marker = {"marker": "o", "markersize": 3} if trends["period"].max() < 30 else {}
    handles = []
    controls = trends[trends["treatment_date"].isna()]
    for i, (_, rows) in enumerate(controls.groupby("silo_name", sort=False)):
        rows = rows.sort_values("period")
        line, = axes.plot(rows["period"], rows["y"], color=CONTROL_COLOR, linewidth=1.2, label="Control silos", **marker)
        if i == 0:
            handles.append(line)

    # Every silo keeps its colour when only some of the treated silos are shown
    for i, silo in enumerate(treated["silo_name"]):
        if silo not in set(shown["silo_name"]):
            continue
        rows = trends[trends["silo_name"] == silo].sort_values("period")
        color, style = SERIES_COLORS[i % len(SERIES_COLORS)], SERIES_LINESTYLES[i // len(SERIES_COLORS) % len(SERIES_LINESTYLES)]
        start = shown["treatment_time"][shown["silo_name"] == silo].iloc[0]
        handles += axes.plot(rows["period"], rows["y"], color=color, linestyle=style, linewidth=1.8, label=f"{silo} ({start})", **marker)
    first_treated = trends.loc[trends["silo_name"].isin(shown["silo_name"])]
    for start in (first_treated["period"] - first_treated["time_since_treatment"]).unique():
        axes.axvline(start, **TREATMENT_LINE)
    date_axis(axes, trends)
    axes.set(xlabel="Period", ylabel=outcome.capitalize())
    handles.append(plt.Line2D([], [], label="First treated period", **TREATMENT_LINE))
    return finish(figure, handles, title or f"Parallel trends: {outcome} by period")


def draw_changes(plt, trends, shown, notyet, weights, controls, outcome, size, title):

    # One panel for each treated silo that is observed in the period before its treatment
    panels = [(name, start, changes_since_treatment(trends, name, notyet, weights))
              for name, start in zip(shown["silo_name"], shown["treatment_time"])]
    panels = [panel for panel in panels if not np.isnan(panel[2].treated).all()]
    if not panels:
        raise UndidError("None of the treated silos is observed in the period before its treatment.")
    ncols = math.ceil(math.sqrt(len(panels))) if len(panels) > 3 else len(panels)
    nrows = math.ceil(len(panels) / ncols)
    size = size or ((8, 5) if len(panels) == 1 else (max(8, 3 * ncols), 1.7 + 2.3 * nrows))
    figure, grid = plt.subplots(nrows, ncols, figsize=size, sharex=True, sharey=True, squeeze=False, layout="constrained")
    marker = {"marker": "o", "markersize": 3} if trends["period"].max() < 30 else {}
    average = controls == "average"
    for axes, (name, start, change) in zip(grid.flat, panels):
        periods = np.arange(len(change.treated))
        lines = axes.plot(periods, change.average if average else change.controls, linewidth=1.8 if average else 1.2,
                          color=CONTROL_AVERAGE_COLOR if average else CONTROL_COLOR,
                          label="Average of the control silos" if average else "Control silos", **marker)
        own = axes.plot(periods, change.treated, color=SERIES_COLORS[0], linewidth=1.8, label="Treated silo", **marker)
        treatment = axes.axvline(change.g, label="First treated period", **TREATMENT_LINE)
        axes.set_title(f"{name} (treated {start})")
        date_axis(axes, trends, max(3, MAX_DATES // ncols))
    for i, axes in enumerate(grid.flat):
        if i >= len(panels):
            axes.set_visible(False)
        elif i + ncols >= len(panels):
            axes.tick_params(axis="x", labelbottom=True)
            axes.set_xlabel("Period")
    figure.supylabel(f"Change in {outcome}", fontsize=9.5)
    return finish(figure, [own[0], *lines[:1], treatment], title or "Parallel trends: changes since the pre-treatment period")


def draw_event(plt, estimates, outcome, ci, size, title):

    # The means by event time as a black line, with light blue confidence intervals
    figure, axes = plt.subplots(figsize=size or (8, 5), layout="constrained")
    handles = axes.plot(estimates["time_since_treatment"], estimates["y"], color=ESTIMATE_COLOR, marker="o", markersize=4.5,
                        linewidth=1.5, label="Mean of the treated silos", zorder=3)
    drawn = estimates[estimates["ci_lower"].notna()]
    if len(drawn) > 0:
        handles.append(axes.errorbar(drawn["time_since_treatment"], drawn["y"], yerr=drawn["ci_upper"] - drawn["y"], fmt="none",
                                     ecolor=INTERVAL_COLOR, elinewidth=1.8, capsize=4, capthick=1.8, zorder=2,
                                     label=f"{100 * ci:g}% confidence interval"))
    handles.append(axes.axvline(0, label="First treated period", **TREATMENT_LINE))
    axes.xaxis.get_major_locator().set_params(integer=True)
    axes.set(xlabel="Periods since treatment", ylabel=outcome.capitalize())
    return finish(figure, handles, title or f"Event study: {outcome} of the treated silos")
