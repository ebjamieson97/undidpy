import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from helpers import COMMON, STAGGERED
from matplotlib.colors import to_hex

from undidpy import UndidError, undid_stage_three
from undidpy.inference import mean_estimate
from undidpy.plots import CONTROL_AVERAGE_COLOR, CONTROL_COLOR, SERIES_COLORS, changes_since_treatment, event_study

matplotlib.use("Agg")


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def result(folder=STAGGERED, **options):
    return undid_stage_three(folder, nperm=1, **options)


def panels(figure):
    return [axes for axes in figure.axes if axes.get_visible()]


def lines(axes, color):
    return [line for line in axes.get_lines() if to_hex(line.get_color()) == color and len(line.get_xdata()) > 2]


def legend(figure):
    return [text.get_text() for text in figure.legends[0].get_texts()]


def test_conditional():
    figure = result().plot()
    axes, = panels(figure)
    assert len(lines(axes, CONTROL_COLOR)) == 6 and len(axes.get_lines()) == 12 + 5
    assert legend(figure)[:2] == ["Control silos", "71 (1991)"]
    # A silo keeps its colour when only some are shown
    axes, = panels(result().plot(treated_silos=58))
    assert len(lines(axes, SERIES_COLORS[1])) == 1 and len(lines(axes, SERIES_COLORS[0])) == 0
    assert len(panels(result(COMMON).plot())) == 1


@pytest.mark.parametrize("notyet", [False, True])
@pytest.mark.parametrize("weights", ["both", "none"])
def test_gap_of_conditional2_is_the_att(notyet, weights):
    fitted = result(covariates=True, implementation="region", notyet=notyet, weights=weights)
    for silo, att_rt in fitted.att_rt.groupby("silo_name"):
        change = changes_since_treatment(fitted.trends, silo, notyet, weights == "both")
        gap = (change.treated - change.average)[change.g:]
        assert np.isfinite(gap).all()
        np.testing.assert_allclose(gap, att_rt["att"], atol=1e-12)
        assert change.treated[change.g - 1] == 0 and change.average[change.g - 1] == 0


def test_conditional2():
    figure = result().plot("conditional2")
    assert len(panels(figure)) == 6 and panels(figure)[0].get_title() == "71 (treated 1991)"
    assert all(len(lines(axes, CONTROL_AVERAGE_COLOR)) == 1 for axes in panels(figure))
    figure = result().plot("conditional2", treated_silos=[71, "58"], controls="separate", title="My title")
    assert [len(lines(axes, CONTROL_COLOR)) for axes in panels(figure)] == [6, 6]
    assert figure._suptitle.get_text() == "My title"
    with pytest.raises(UndidError, match="only available for staggered"):
        result(COMMON).plot("conditional2")


def test_event_study():
    fitted = result(covariates=True)
    shown = fitted.trends[fitted.trends["treatment_date"].notna()]
    estimates = event_study(fitted.trends, shown, True, "hc1", (-2, 6), 0.95, 3).set_index("time_since_treatment")
    assert estimates.index.tolist() == list(range(-2, 7))
    rows = shown[shown["time_since_treatment"] == 1]
    att, se, _ = mean_estimate(rows["y"].to_numpy(), rows["n"].to_numpy(), "hc1")
    np.testing.assert_allclose(estimates.loc[1, ["y", "se"]], [att, se])
    assert estimates.loc[1, "ci_upper"] - att == pytest.approx(2.5705818356 * se)
    # Intervals only with at least three silos
    np.testing.assert_array_equal(estimates["ci_lower"].notna(), estimates["n_silos"] >= 3)
    figure = fitted.plot("event", event_window=(-2, 6))
    assert legend(figure) == ["Mean of the treated silos", "95% confidence interval", "First treated period"]
    assert "95% confidence interval" not in legend(fitted.plot("event", ci=0))


def test_errors():
    fitted = result()
    for options, message in [({"plot_type": "trends"}, "'plot_type' must be one of"), ({"treated_silos": "73"}, "not treated silos"),
                             ({"controls": "all"}, "'controls' must be one of"), ({"ci": 1}, "'ci' must be"),
                             ({"plot_type": "event", "event_window": 3}, "two numbers"),
                             ({"plot_type": "event", "event_window": (50, 60)}, "No observations")]:
        with pytest.raises(UndidError, match=message):
            fitted.plot(**options)


def test_style_of_the_user_is_kept():
    before = dict(matplotlib.rcParams)
    result().plot()
    assert before == dict(matplotlib.rcParams)
