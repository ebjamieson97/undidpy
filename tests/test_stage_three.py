# On the merit data (12 states). The numbers are those of undidR 4.0.0.

import shutil

import numpy as np
import pandas as pd
import pytest
from helpers import COMMON, STAGGERED, TREATED

from undidpy import UndidError, UndidWarning, undid_stage_three

SILOS = ["46", "54", "23", "86", "32", "58", "64", "59", "85", "57", "71", "73"]


@pytest.mark.parametrize("folder, agg, covariates, implementation, att, se, jackknife", [
    (STAGGERED, "cohort", False, "blended", .0758568774, .0358027781, .0406666638),
    (STAGGERED, "region", True, "blended", .0724957456, .0262040168, .0356810336),
    (STAGGERED, "calendar", True, "region", .0765012486, .0122624477, .0343399241),
    (STAGGERED, "simple", False, "blended", .0758568774, .0191824051, .0406666638),
    (COMMON, "cohort", True, "region", .0205499582, .0386745861, .0381278468),
])
def test_same_as_undidr(folder, agg, covariates, implementation, att, se, jackknife):
    result = undid_stage_three(folder, agg, covariates=covariates, implementation=implementation, nperm=400)
    np.testing.assert_allclose(result.agg[["att", "se", "jknife_se"]].to_numpy()[0], [att, se, jackknife], rtol=1e-7)


def test_implementations_are_the_same_without_covariates():
    blended, region = (undid_stage_three(STAGGERED, implementation=name, nperm=1) for name in ("blended", "region"))
    np.testing.assert_allclose(blended.sub["att"], region.sub["att"], rtol=1e-12)
    np.testing.assert_allclose(blended.att_rt["att"], region.att_rt["att"], rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("folder, options", [
    (STAGGERED, {}), (STAGGERED, {"agg": "time", "notyet": True, "covariates": True}),
    (STAGGERED, {"agg": "calendar", "implementation": "region", "weights": "none"}), (COMMON, {"covariates": True}),
])
def test_jackknife_leaves_out_one_silo_at_a_time(folder, options):
    result = undid_stage_three(folder, nperm=1, **options)
    names = result.trends["silo_name"].unique()
    estimates = np.array([undid_stage_three(folder, nperm=1, omit=name, **options).coef()["ATT"] for name in names])
    n = len(estimates)
    se = np.sqrt((n - 1) / n * np.sum((estimates - estimates.mean()) ** 2))
    assert result.stderror(type="jackknife")["ATT"] == pytest.approx(se, rel=1e-9)


def test_common_adoption_is_a_two_way_fixed_effects_regression():
    result = undid_stage_three(COMMON, nperm=1)
    trends = result.trends
    treated = (trends["treatment_date"].notna() & (trends["time_since_treatment"] >= 0)).to_numpy(dtype=float)
    design = np.column_stack([treated, pd.get_dummies(trends["silo_name"]), pd.get_dummies(trends["period"])]).astype(float)
    root = np.sqrt(trends["n"].to_numpy())
    att = np.linalg.lstsq(design * root[:, None], trends["mean_outcome"] * root, rcond=None)[0][0]
    assert result.coef()["ATT"] == pytest.approx(att, rel=1e-9)
    assert result.specs.adoption == "common" and result.sub is None and result.att_rt is None


def test_defaults():
    result = undid_stage_three(STAGGERED, nperm=1)
    specs = result.specs
    assert (specs.agg, specs.weights, specs.implementation, specs.hc) == ("cohort", "both", "blended", "hc1")
    assert (specs.period, specs.start_date, specs.end_date) == ("1 year", "1989", "2000")
    assert result.sub["group"].tolist() == ["1991", "1993", "1996", "1997", "1998"]
    assert result.sub["weight"].sum() == pytest.approx(1)


def test_weights_default_to_the_choice_of_stage_one(tmp_path):
    for file in STAGGERED.glob("*.csv"):
        table = pd.read_csv(file, dtype=str, keep_default_na=False)
        if "weights" in table:
            table["weights"] = "none"
        table.to_csv(tmp_path / file.name, index=False)
    default, chosen = undid_stage_three(tmp_path, verbose=None), undid_stage_three(STAGGERED, weights="none", verbose=None)
    assert default.specs.weights == "none"
    assert default.coef().tolist() == pytest.approx(chosen.coef().tolist())
    for file in tmp_path.glob("trends_data_*.csv"):
        pd.read_csv(file, dtype=str, keep_default_na=False).drop(columns="weights").to_csv(file, index=False)
    assert undid_stage_three(tmp_path, verbose=None).specs.weights == "none"


def test_seed():
    state = np.random.get_state()[1].copy()
    first, second = (undid_stage_three(STAGGERED, seed=5, nperm=500) for _ in range(2))
    pd.testing.assert_frame_equal(first.sub, second.sub)
    pd.testing.assert_frame_equal(first.agg, second.agg)
    np.testing.assert_array_equal(state, np.random.get_state()[1])


def test_all_permutations_are_used_if_there_are_few():
    with pytest.warns(UndidWarning, match="Setting nperm to 5"):
        assert undid_stage_three(COMMON).specs.nperm == 5


def test_progress_messages(capsys):
    undid_stage_three(STAGGERED, nperm=1000)
    assert "Completed 500 of 1000 permutations" in capsys.readouterr().out
    undid_stage_three(STAGGERED, nperm=1000, verbose=None)
    assert capsys.readouterr().out == ""


def test_policies():
    policies = {71: "A", 58: "A", 64: "A", "59": "B 2", "85": "B 2", "57": "B 2"}
    result = undid_stage_three(STAGGERED, "policy_cohort", nperm=400, treated_policies=policies, combine_policies=True)
    att = result.coef()
    assert att.index.tolist() == ["Pooled", "A", "B 2"] and att["Pooled"] == pytest.approx((att["A"] + att["B 2"]) / 2)
    assert result.sub["policy"].unique().tolist() == ["A", "B 2"]
    weighted = undid_stage_three(STAGGERED, "policy", nperm=1, treated_policies=policies, combine_policies=True,
                                 policy_weighting="treated_cells")
    cells = result.att_rt["policy"].value_counts()
    np.testing.assert_allclose(weighted.agg["policy_weight"][1:], cells[["A", "B 2"]] / cells.sum())


def test_only_and_omit():
    omitted = undid_stage_three(STAGGERED, nperm=1, omit=[71, "73"])
    only = undid_stage_three(STAGGERED, nperm=1, only=SILOS[:-2])
    assert omitted.coef()["ATT"] == only.coef()["ATT"]
    # A single treatment time is left: common adoption
    assert undid_stage_three(STAGGERED, nperm=1, omit=["71", "58", "64", "57"]).specs.adoption == "common"


def test_unknown_names_in_only_and_omit():
    with pytest.warns(UndidWarning, match="names in 'omit' are not silos in the data: 72"):
        omitted = undid_stage_three(STAGGERED, nperm=1, omit=[72, 73])
    assert omitted.coef()["ATT"] == undid_stage_three(STAGGERED, nperm=1, omit=73).coef()["ATT"]


@pytest.mark.parametrize("kind", ["filled_diff_df", "trends_data"])
def test_second_copy_of_a_file(tmp_path, kind):
    for path in STAGGERED.glob("*.csv"):
        shutil.copy(path, tmp_path)
    shutil.copy(STAGGERED / f"{kind}_71.csv", tmp_path / f"{kind}_71 (1).csv")
    with pytest.raises(UndidError, match=rf"The silo 71 is in more than one CSV file: {kind}_71 \(1\).csv, {kind}_71.csv"):
        undid_stage_three(tmp_path, nperm=1)


def test_empty_rows_in_the_files(tmp_path):
    for path in STAGGERED.glob("*.csv"):
        text = path.read_text(encoding="utf-8")
        (tmp_path / path.name).write_text(text + "," * text.split("\n")[0].count(",") + "\n", encoding="utf-8")
    assert undid_stage_three(tmp_path, nperm=1).coef()["ATT"] == undid_stage_three(STAGGERED, nperm=1).coef()["ATT"]


def copy_files(folder, *leave_out):
    for path in STAGGERED.glob("*.csv"):
        if path.name not in leave_out:
            shutil.copy(path, folder)


def test_silo_with_only_one_of_its_files(tmp_path):
    copy_files(tmp_path, "filled_diff_df_58.csv")
    with pytest.warns(UndidWarning, match="a trends_data CSV file but no filled_diff_df CSV file in the folder, so they are left out: 58"):
        result = undid_stage_three(tmp_path, nperm=1)
    assert result.coef()["ATT"] == undid_stage_three(STAGGERED, nperm=1, omit=58).coef()["ATT"]


def test_silo_without_trends_data(tmp_path):
    copy_files(tmp_path, "trends_data_58.csv")
    with pytest.warns(UndidWarning, match="no trends_data CSV file in the folder, so they are left out: 58"):
        undid_stage_three(tmp_path, implementation="region", nperm=1)


def test_silo_with_other_periods(tmp_path):
    copy_files(tmp_path)
    path = tmp_path / "trends_data_58.csv"
    trends = pd.read_csv(path)
    trends[trends["time"] > 1990].to_csv(path, index=False)         # (fewer years at the start are not a problem)
    undid_stage_three(tmp_path, nperm=1)
    trends[trends["time"] % 2 == 1].assign(freq="2 years").to_csv(path, index=False)
    with pytest.raises(UndidError, match="made with another empty_diff_df.csv .* other periods: 58"):
        undid_stage_three(tmp_path, nperm=1)
    undid_stage_three(tmp_path, nperm=1, omit=58)


def test_files_that_cannot_be_used(tmp_path):
    copy_files(tmp_path)
    (tmp_path / "trends_data_summary.csv").write_text("name,mean\na,1\n", encoding="utf-8")
    with pytest.raises(UndidError, match="trends_data_summary.csv is not a trends data CSV file: it has no column silo_name"):
        undid_stage_three(tmp_path)
    trends = pd.read_csv(STAGGERED / "trends_data_58.csv", dtype=str)
    trends.assign(silo_name="new", n="n/a").to_csv(tmp_path / "trends_data_summary.csv", index=False)
    with pytest.raises(UndidError, match="column n has a value that is not a number: 'n/a'"):
        undid_stage_three(tmp_path)


def test_covariates_of_a_silo_that_used_them(tmp_path):
    copy_files(tmp_path)
    path = tmp_path / "trends_data_23.csv"
    path.write_text(path.read_text(encoding="utf-8").replace("asian;black;male", "none"), encoding="utf-8")
    assert undid_stage_three(tmp_path, nperm=1, covariates=True).specs.covariates == ["asian", "black", "male"]


def test_region_needs_only_the_trends_data(tmp_path):
    for path in STAGGERED.glob("trends_data_*.csv"):
        shutil.copy(path, tmp_path)
    region = undid_stage_three(tmp_path, implementation="region", nperm=1)
    assert region.coef()["ATT"] == pytest.approx(.0758568774) and region.diff is None
    with pytest.raises(UndidError, match="No filled diff_df CSV files"):
        undid_stage_three(tmp_path, implementation="blended", nperm=1)


def test_errors(tmp_path):
    policies = dict.fromkeys(TREATED, "A")
    for options, message in [
        ({"agg": "state"}, "'agg' must be one of"), ({"weights": "all"}, "'weights' must be one of"),
        ({"hc": 5}, "'hc' must be one of"), ({"nperm": 0}, "'nperm' must be"), ({"nperm": 1.5}, "'nperm' must be"),
        ({"covariates": 2}, "'covariates' must be"), ({"notyet": "yes"}, "'notyet' must be"),
        ({"implementation": "int"}, "'implementation' must be one of"),
        ({"agg": "policy", "treated_policies": {"71": "A"}}, "has no policy for"),
        ({"agg": "policy", "treated_policies": "A"}, "must be a dictionary"),
        ({"agg": "policy", "treated_policies": policies | {"73": "A"}}, "not treated silos"),
        ({"agg": "policy", "policy_weighting": "treated_obs"}, "combine_policies=True"),
        ({"only": 1}, "No data remaining"), ({"ri_kernel_cutoff": -1}, "'ri_kernel_cutoff' must be"),
    ]:
        with pytest.raises(UndidError, match=message):
            undid_stage_three(STAGGERED, **options)
    with pytest.raises(UndidError, match="does not exist"):
        undid_stage_three("no such folder")
    with pytest.raises(UndidError, match="No filled diff_df or trends data"):
        undid_stage_three(tmp_path)


def test_warnings():
    with pytest.warns(UndidWarning, match="'notyet' is not applicable"):
        undid_stage_three(COMMON, notyet=True)
    with pytest.warns(UndidWarning, match="2 treated silos and 2 control silos"):
        result = undid_stage_three(STAGGERED, only=["71", "58", "73"], nperm=400)
    assert np.isnan(result.stderror(type="jackknife")["ATT"])


def test_display_and_methods(capsys):
    result = undid_stage_three(STAGGERED, covariates=True, seed=1, nperm=1)
    text = str(result)
    assert repr(result) == result.summary() == text
    for part in ("staggered", "asian, black, male", "blended", "never-treated silos", "1 year, from 1989 to 2000", "Aggregate ATT",
                 "Treatment Time"):
        assert part in text
    assert result.coef("sub").index.tolist() == result.sub["group"].tolist()
    assert len(undid_stage_three(COMMON, nperm=1).coef("sub")) == 0
    rgt = undid_stage_three(STAGGERED, "rgt", nperm=1)
    assert "more in the table `sub`" in str(rgt) and rgt.sub["group"][0] == "57: 1998;1998"
    undid_stage_three(STAGGERED, nperm=1, check_anon_size=True)
    assert "anonymize_size" in capsys.readouterr().out
