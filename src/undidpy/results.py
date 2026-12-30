###########################################################################################
# results.py: the object that undid_stage_three() returns                                 #
#                                                                                         #
#   Section 1: UndidResult                                                                #
#   Section 2: Building it                                                                #
#   Section 3: Display                                                                    #
###########################################################################################

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._messages import check_option
from .periods import format_dates
from .staggered_adoption import AGGREGATIONS, is_policy_agg

ESTIMATE_COLUMNS = ["att", "se", "pval", "jknife_se", "jknife_pval", "ri_pval"]

###########################################################################################
# Section 1: UndidResult                                                                  #
###########################################################################################

@dataclass(frozen=True)
class UndidSpecs:
    """The settings behind an `UndidResult`."""

    agg: str
    adoption: str
    implementation: str
    weights: str
    covariates: list
    notyet: bool
    hc: str
    period: str
    start_date: str
    end_date: str
    nperm: float
    seed: int | None
    combine_policies: bool
    policy_weighting: str
    date_format: str


@dataclass(frozen=True, eq=False, repr=False)
class UndidResult:
    """The results of `undid_stage_three`. Printing them shows a summary.

    Attributes
    ----------
    agg : pandas.DataFrame
        The aggregate ATT or, for the policy options of ``agg``, the ATT of each policy (after the pooled ATT if
        ``combine_policies=True``).
    sub : pandas.DataFrame or None
        The subaggregate ATTs, one row for each `group`. None if there are none. ``weight`` is the weight of each of them in
        the aggregate ATT (or in the ATT of its policy). It is NaN if all have the same weight.
    att_rt : pandas.DataFrame or None
        The ATT(r,t) of each treated silo (``silo_name``) and period (``t``), with the silo's treatment time ``g`` and the number
        of control silos behind it. None under common adoption.
    specs : UndidSpecs
        The settings, such as ``specs.adoption`` (``"staggered"`` or ``"common"``) and ``specs.nperm``.
    diff, trends : pandas.DataFrame or None
        The contents of the CSV files that were used.

    Notes
    -----
    In ``agg`` and ``sub``, the estimate is in ``att``, its standard error and p-value in ``se`` and ``pval``, the jackknife
    standard error and p-value in ``jknife_se`` and ``jknife_pval``, and the randomization inference p-value in ``ri_pval``.
    Entries that could not be computed are NaN.
    """

    agg: pd.DataFrame
    sub: pd.DataFrame | None
    att_rt: pd.DataFrame | None
    specs: UndidSpecs
    diff: pd.DataFrame | None
    trends: pd.DataFrame | None

    def _estimates(self, level):

        # The estimates of a level, with the names of the groups or policies as the index
        if check_option(level, "level", ("agg", "sub")) == "agg":
            names = self.agg["policy"] if "policy" in self.agg.columns else pd.Series(["ATT"])
            return self.agg.set_index(names.rename(None))
        if self.sub is None:
            return pd.DataFrame({name: [] for name in ESTIMATE_COLUMNS}, dtype=float)
        return self.sub.set_index(self.sub["group"].rename(None))

    def coef(self, level="agg"):
        """The ATTs as a Series: the aggregate ATT (``level="agg"``) or the subaggregate ATTs (``level="sub"``)."""
        return self._estimates(level)["att"].copy()

    def stderror(self, level="agg", type="hc"):
        """The standard errors of ``coef(level)`` as a Series, from the HC estimator (``type="hc"``) or the jackknife
        (``type="jackknife"``)."""
        type = check_option(type, "type", ("hc", "jackknife"))
        return self._estimates(level)["se" if type == "hc" else "jknife_se"].copy()

    def summary(self):
        """The printed summary, as a string."""
        return summary_text(self)

    def plot(self, plot_type="conditional", **options):
        """Draw a plot of the silos' mean outcomes, which come from the trends data CSV files. Needs Matplotlib.

        Parameters
        ----------
        plot_type : {"conditional", "conditional2", "event"}, default "conditional"
            - ``"conditional"``: parallel trends, the mean outcome of every silo in every period.
            - ``"conditional2"``: parallel trends as changes since the period before treatment, one panel for each treated
              silo, next to its control silos. Only for staggered adoption.
            - ``"event"``: event study, the mean outcome of the treated silos by period relative to treatment.
        treated_silos : str or list of str, optional
            The treated silos to show. Defaults to all of them.
        controls : {"average", "separate"}, default "average"
            For ``"conditional2"``: show the average of the control silos, or a line for each of them.
        weights : bool, optional
            Whether averages across silos are weighted by their numbers of observations. Defaults to what
            `undid_stage_three` used.
        event_window : tuple of two numbers, optional
            For ``"event"``: the first and the last period relative to treatment, such as ``(-5, 5)``.
        ci : float, default 0.95
            For ``"event"``: the level of the confidence intervals. 0 for none.
        groupmin : int, default 3
            For ``"event"``: confidence intervals are only drawn for estimates from at least this number of treated silos.
        size : tuple of two numbers, optional
            The width and height of the figure in inches.
        title : str, optional
            A title that replaces the default one.

        Returns
        -------
        matplotlib.figure.Figure

        Notes
        -----
        With covariates, the plots show the covariate-adjusted mean outcomes (``lambda_covariates`` in the trends data), which
        are the estimates behind ``implementation="region"``.

        In the plot ``"conditional2"``, both lines are zero in the period before treatment. With ``implementation="region"``, or
        without covariates, the gap between them is ATT(r,t) in every treated period. Before treatment, the gap should be close
        to zero if the trends were parallel.
        """
        from .plots import draw

        return draw(self, plot_type, **options)

    def __repr__(self):
        return summary_text(self)


###########################################################################################
# Section 2: Building it                                                                  #
###########################################################################################

def build_result(results, specs, prepared, diff_df, trends):

    # Arrange the arrays that the estimation returns as tables
    specs = UndidSpecs(**specs)
    by_policy = is_policy_agg(specs.agg)
    agg = pd.DataFrame(results["agg"], columns=ESTIMATE_COLUMNS)
    if by_policy:
        agg.insert(0, "policy", results["policies"])
        if results["pooled"] is not None:
            agg["policy_weight"] = results["omega"]
            pooled = pd.DataFrame([["Pooled", *results["pooled"], np.nan]], columns=agg.columns)
            agg = pd.concat([pooled, agg], ignore_index=True)

    sub = att_rt = None
    if specs.adoption == "staggered":
        dates = format_dates(prepared.dates, specs.date_format)
        if specs.agg != "policy":
            groups = [group_label(key[1:], specs.agg, dates) for key in results["groups"]]
            if by_policy:
                groups = [f"{key[0]}: {group}" for key, group in zip(results["groups"], groups)]
            sub = pd.DataFrame(results["sub"], columns=ESTIMATE_COLUMNS)
            sub.insert(0, "group", groups)
            if by_policy:
                sub.insert(0, "policy", [key[0] for key in results["groups"]])
            sub["weight"] = results["sub_weight"]
        att_rt = results["att_rt"].rename(columns={"silo": "silo_name"})
        att_rt[["g", "t"]] = att_rt[["g", "t"]].apply(lambda column: [dates[i] for i in column])
        if not by_policy:
            att_rt = att_rt.drop(columns="policy")
    return UndidResult(agg, sub, att_rt, specs, diff_df, trends)


def group_label(key, agg, dates):

    # The name of a subaggregate ATT
    names = [str(value) if kind in ("silo", "event_time") else dates[value] for kind, value in zip(AGGREGATIONS[agg][0], key)]
    return f"{names[0]}: {names[1]};{names[2]}" if agg == "rgt" else ";".join(names)


###########################################################################################
# Section 3: Display                                                                      #
###########################################################################################

HEADERS = {"att": "ATT", "se": "SE", "pval": "p-value", "jknife_se": "Jackknife SE", "jknife_pval": "Jackknife p-value",
           "ri_pval": "RI p-value", "weight": "Weight", "policy_weight": "Weight"}

# Number of subaggregate ATTs printed in the summary; the rest are in `sub`
MAX_ROWS_SHOWN = 30


def table_text(names, title, table):

    # A table as text: the names of the rows, and numbers with four decimals
    columns = [name for name in table.columns if name in HEADERS]
    width = max(len(title), *(len(name) for name in names))
    lines = ["  ".join([title.ljust(width), *(HEADERS[name].rjust(max(8, len(HEADERS[name]))) for name in columns)])]
    lines.append("-" * len(lines[0]))
    for name, row in zip(names, table[columns].itertuples(index=False)):
        cells = [("" if np.isnan(value) else f"{value:.4f}").rjust(max(8, len(HEADERS[column]))) for column, value in zip(columns, row)]
        lines.append("  ".join([name.ljust(width), *cells]).rstrip())
    return "\n".join(lines)


def summary_text(result):

    # The settings, the aggregate results and the subaggregate results
    specs = result.specs
    lines = ["UNDID results",
             f"  Adoption:        {specs.adoption}",
             f"  Aggregation:     {specs.agg}",
             f"  Weights:         {specs.weights}",
             f"  Covariates:      {', '.join(specs.covariates) or 'none'}"]
    if specs.covariates and specs.adoption == "staggered":
        lines.append(f"  Implementation:  {specs.implementation}")
    if specs.adoption == "staggered":
        lines.append(f"  Controls:        never-treated{' and not-yet-treated' if specs.notyet else ''} silos")
    lines += [f"  Periods:         {specs.period}, from {specs.start_date} to {specs.end_date}",
              f"  Standard errors: {specs.hc.upper()}",
              f"  Permutations:    {'none' if np.isnan(specs.nperm) else int(specs.nperm)}", ""]
    names = result.agg["policy"].tolist() if "policy" in result.agg.columns else ["Aggregate ATT"]
    lines.append(table_text(names, "Policy" if "policy" in result.agg.columns else "", result.agg))
    if result.sub is not None:
        shown = result.sub.iloc[:MAX_ROWS_SHOWN]
        lines += ["", table_text(shown["group"].tolist(), AGGREGATIONS[specs.agg][1], shown)]
        if len(result.sub) > MAX_ROWS_SHOWN:
            lines.append(f"... and {len(result.sub) - MAX_ROWS_SHOWN} more in the table `sub`")
    return "\n".join(lines)
