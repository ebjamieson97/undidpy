import numpy as np
import pandas as pd
import pytest
from helpers import panel

from undidpy import UndidError, UndidWarning, create_diff_df, create_init_csv, undid_stage_two

DATA = panel()


@pytest.fixture
def folder(tmp_path):
    create_init_csv(["a", "b", "c"], "2000", "2007", ["2003", "2005", "control"], filepath=tmp_path)
    create_diff_df(tmp_path / "init.csv", "yyyy", "year", covariates=["x1", "group"], implementation="both", filepath=tmp_path)
    return tmp_path


def stage_two(folder, data=None, silo="a", time="year", outcome="y", file="empty_diff_df.csv", **options):
    data = DATA if data is None else data
    return undid_stage_two(folder / file, silo, data[data["silo"] == silo], time, outcome, filepath=folder, **options)


def test_kinds_of_dates_and_categories_give_the_same_files(folder):
    before = DATA.copy()
    expected = stage_two(folder, factor="group")
    data = DATA.assign(text=DATA["year"].astype(str), date=pd.to_datetime(DATA["year"].astype(str) + "-01-01"),
                       decimal=DATA["year"].astype(float), period=pd.PeriodIndex(DATA["year"].astype(str), freq="Y"))
    data["day"] = data["date"].dt.date
    for time in ("text", "date", "decimal", "period", "day"):
        result = stage_two(folder, data, time=time, factor="group", silo_date_format="yyyy" if time == "text" else None)
        pd.testing.assert_frame_equal(result.diff_df, expected.diff_df)
        pd.testing.assert_frame_equal(result.trends_data, expected.trends_data)
    for group in ("g" + DATA["group"].astype(str), DATA["group"].astype("category")):
        result = stage_two(folder, DATA.assign(group=group))
        pd.testing.assert_frame_equal(result.diff_df, expected.diff_df)
    pd.testing.assert_frame_equal(DATA, before)


def test_estimates_are_those_of_the_regressions(folder):
    result = stage_two(folder)
    own = DATA[DATA["silo"] == "a"]
    np.testing.assert_allclose(result.trends_data["mean_outcome"], own.groupby("year")["y"].mean())
    assert result.trends_data["n"].tolist() == [40] * 8

    # `region`: the period effects of one regression with all periods
    years = pd.get_dummies(own["year"]).to_numpy(dtype=float)
    design = np.column_stack([years, own[["x1", "group"]]])
    np.testing.assert_allclose(result.trends_data["lambda_covariates"], np.linalg.lstsq(design, own["y"], rcond=None)[0][:8])

    # `blended`: a regression with only the two periods of the difference, and its HC3 variance
    row = result.diff_df[result.diff_df["diff_times"] == "2004;2002"].iloc[0]
    two = own[own["year"].isin([2002, 2004])]
    after = (two["year"] == 2004).to_numpy(dtype=float)
    for names, estimate in (([], row["diff_estimate"]), (["x1", "group"], row["diff_estimate_covariates"])):
        design = np.column_stack([np.ones(len(two)), after, two[names]])
        assert np.linalg.lstsq(design, two["y"], rcond=None)[0][1] == pytest.approx(estimate, rel=1e-10)


def test_rounded_numbers_of_observations(folder):
    result = stage_two(folder, anonymize_weights=True, anonymize_size=25)
    assert set(result.trends_data["n"]) == {50} and set(result.trends_data["anonymize_size"]) == {25}


def test_without_covariates(folder):
    result = stage_two(folder, consider_covariates=False)
    assert result.trends_data["lambda_covariates"].isna().all() and result.trends_data["mean_outcome"].notna().all()


def test_only_trends_data_for_region(folder, capsys):
    create_diff_df(folder / "init.csv", "yyyy", "year", implementation="region", filepath=folder, filename="region.csv")
    assert stage_two(folder, file="region.csv").diff_df is None
    assert not (folder / "filled_diff_df_a.csv").exists() and (folder / "trends_data_a.csv").exists()
    assert "This is the only file needed from this silo" in capsys.readouterr().out


def test_warnings(folder):
    data = DATA.copy()
    data.loc[data.index[:5], "x1"] = np.nan
    with pytest.warns(UndidWarning, match="missing values"):
        stage_two(folder, data)
    data.loc[data.index[:5], "x1"] = np.inf
    with pytest.warns(UndidWarning, match="Infinite values"):
        stage_two(folder, data)
    with pytest.warns(UndidWarning, match="No obs found for: 2002"):
        stage_two(folder, DATA[DATA["year"] != 2002])
    with pytest.warns(UndidWarning, match="are not covariates"):
        stage_two(folder, factor="z")
    with pytest.warns(UndidWarning, match="only one category"):
        stage_two(folder, DATA.assign(group="g"))
    create_diff_df(folder / "init.csv", "yyyy", "year", covariates=["x1", "x2"], filepath=folder)
    with pytest.warns(UndidWarning, match="Collinear covariates were dropped"):
        stage_two(folder, DATA.assign(x2=2 * DATA["x1"]))


def test_errors(folder):
    text = DATA.assign(text=DATA["year"].astype(str))
    for options, message in [
        ({"data": text, "time": "text"}, "'silo_date_format' must be specified"),
        ({"data": text, "time": "text", "silo_date_format": "yyyy-mm-dd"}, "does not match the date format"),
        ({"anonymize_weights": True, "anonymize_size": 0}, "'anonymize_size' must be"),
        ({"consider_covariates": 2}, "'consider_covariates' must be"),
        ({"silo": "z"}, "is not in the empty_diff_df.csv"),
        ({"outcome": "none"}, "there is no column"),
        ({"data": text, "outcome": "text"}, "must be numeric"),
        ({"data": DATA.drop(columns="x1")}, "Could not find the covariates"),
    ]:
        with pytest.raises(UndidError, match=message):
            stage_two(folder, **options)
    with pytest.raises(TypeError):
        undid_stage_two(folder / "empty_diff_df.csv", "a", [1, 2], "year", "y", filepath=folder)
    create_init_csv(["a", "b"], "2000", "2007", ["2003", "control"], filepath=folder)
    create_diff_df(folder / "init.csv", "yyyy", "year", filepath=folder)
    with pytest.raises(UndidError, match="at least one observation before"):
        stage_two(folder, DATA[DATA["year"] > 2004])
