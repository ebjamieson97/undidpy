import pandas as pd
import pytest
from helpers import COMMON, STAGGERED, TREATED

from undidpy import UndidError, UndidWarning, create_diff_df, create_init_csv, undid_date_formats, undid_stage_two


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


@pytest.mark.parametrize("folder, implementation", [(STAGGERED, "both"), (COMMON, "blended")])
def test_files_of_the_merit_data(folder, implementation, tmp_path):
    expected = read(folder / "init.csv")
    init = create_init_csv(expected["silo_name"], "1989", "2000", expected["treatment_time"], filepath=tmp_path)
    pd.testing.assert_frame_equal(read(tmp_path / "init.csv"), expected)
    assert len(init) == len(expected)
    create_diff_df(tmp_path / "init.csv", "yyyy", "year", covariates=["asian", "black", "male"], implementation=implementation,
                   filepath=tmp_path, filename="diff.csv")
    pd.testing.assert_frame_equal(read(tmp_path / "diff.csv"), read(folder / "empty_diff_df.csv"))


def test_silo_names_and_times_can_be_numbers(tmp_path):
    create_init_csv([71, 73.0], 1989, 2000, [1991, "control"], covariates=["x1", "x2"], filepath=tmp_path)
    init = read(tmp_path / "init.csv")
    assert init["silo_name"].tolist() == ["71", "73"] and init["treatment_time"].tolist() == ["1991", "control"]
    assert init["covariates"].tolist() == ["x1;x2", "x1;x2"]


def test_implementation_can_be_a_list(tmp_path):
    create_init_csv(TREATED.keys() | {"73"}, 1989, 2000, [TREATED.get(name, "control") for name in TREATED.keys() | {"73"}],
                    filepath=tmp_path)
    diff_df = create_diff_df(tmp_path / "init.csv", "yyyy", "year", implementation=["region", "blended"], filepath=tmp_path)
    assert set(diff_df["implementation"]) == {"region;blended"}


@pytest.mark.parametrize("silos, times, message", [
    (["a", "b", "c"], ["2002", "control"], "must have the same"),
    (["a"], ["2002"], "at least two silos"),
    (["a", "a"], ["2002", "control"], "more than once"),
    (["a", "b"], ["2002", "2003"], "control"),
    (["a", "b"], ["control", "control"], "date"),
    (["a", "b"], ["2002m1", "control"], "same date format"),
    (["a/b", "c"], ["2002", "control"], "names have a slash: a/b"),
])
def test_errors_of_create_init_csv(silos, times, message, tmp_path):
    with pytest.raises(UndidError, match=message):
        create_init_csv(silos, "2000", "2004", times, filepath=tmp_path)


def test_dates_with_one_digit_and_covariates_with_commas(tmp_path):
    path = tmp_path / "init.csv"
    path.write_text('silo_name,start_time,end_time,treatment_time,covariates\na,1/1/2010,12/31/2017,7/1/2013,"age, educ"\n'
                    "b,1/1/2010,12/31/2017,10/15/2014,\nc,1/1/2010,12/31/2017,control,\n", encoding="utf-8")
    diff_df = create_diff_df(path, "mm/dd/yyyy", "year", filepath=tmp_path)
    assert diff_df["gvar"].iloc[0] == "01/01/2014" and set(diff_df["covariates"]) == {"age;educ"}


@pytest.mark.parametrize("content, message", [
    (b"silo_name;start_time\na;2000\n", "semicolons between the values"),
    (b"silo_name,start_time\nQu\xe9bec,2000\n", "not saved as UTF-8"),
    (b"Silo,Start\na,2000\n", "must have the columns"),
])
def test_files_that_cannot_be_read(content, message, tmp_path):
    (tmp_path / "init.csv").write_bytes(content)
    with pytest.raises(UndidError, match=message):
        create_diff_df(tmp_path / "init.csv", "yyyy", "year", filepath=tmp_path)


def test_errors_about_the_file(tmp_path):
    with pytest.raises(UndidError, match=r"\.csv"):
        create_init_csv(["a", "b"], "2000", "2004", ["2002", "control"], filepath=tmp_path, filename="init.txt")
    with pytest.raises(UndidError, match="does not exist"):
        create_init_csv(["a", "b"], "2000", "2004", ["2002", "control"], filepath=tmp_path / "none")


@pytest.mark.parametrize("arguments, message", [
    ({"date_format": "yy"}, "'date_format' must be one of"),
    ({"date_format": "yyyy-mm-dd"}, "does not match the date format"),
    ({"freq": "decade"}, "'freq' must be one of"),
    ({"freq_multiplier": 0}, "positive integer"),
    ({"freq_multiplier": 10}, "only one period"),
    ({"implementation": "int"}, "'implementation' must be"),
    ({"weights": "standard"}, "'weights' must be one of"),
    ({"init_filepath": "nothing.csv"}, "could not be found"),
])
def test_errors_of_create_diff_df(arguments, message, tmp_path):
    create_init_csv(["a", "b", "c"], "2000", "2004", ["2002", "2004", "control"], filepath=tmp_path)
    with pytest.raises(UndidError, match=message):
        create_diff_df(**{"init_filepath": tmp_path / "init.csv", "date_format": "yyyy", "freq": "year", "filepath": tmp_path,
                          **arguments})


@pytest.mark.parametrize("times, multiplier, message", [
    (["2002", "2009", "control"], None, "treated after the end time"),
    (["2000", "2004", "control"], None, "treated at or before the start time"),
    (["2003", "2004", "control"], 2, "THE ESTIMATES MAY BE BIASED"),
])
def test_warnings_of_create_diff_df(times, multiplier, message, tmp_path):
    create_init_csv(["a", "b", "c"], "2000", "2004", times, filepath=tmp_path)
    with pytest.warns(UndidWarning, match=message):
        create_diff_df(tmp_path / "init.csv", "yyyy", "year", freq_multiplier=multiplier, filepath=tmp_path)


def test_date_formats(tmp_path):
    assert "yyyy-mm-dd" in undid_date_formats()
    dates = {"yyyy/mm/dd": "2000/01/01 2003/12/31 2002/01/01", "ddmonyyyy": "01jan2000 31dec2003 01jan2002",
             "yyyym00": "2000m1 2003m12 2002m1", "mm/dd/yyyy": "01/01/2000 12/31/2003 01/01/2002"}
    for date_format, times in dates.items():
        start, end, treatment = times.split()
        create_init_csv(["a", "b"], start, end, [treatment, "control"], filepath=tmp_path)
        diff_df = create_diff_df(tmp_path / "init.csv", date_format, "year", filepath=tmp_path)
        assert treatment in read(tmp_path / "empty_diff_df.csv").loc[0].tolist() and len(diff_df) == 2


def test_files_go_to_a_temporary_folder_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    create_init_csv(["a", "b"], "2000", "2004", ["2002", "control"])
    create_diff_df(tmp_path / "init.csv", "yyyy", "year")
    data = pd.DataFrame({"year": [2000, 2001, 2002, 2003, 2004] * 2, "y": range(10)})
    undid_stage_two(tmp_path / "empty_diff_df.csv", "a", data, "year", "y")
    assert {file.name for file in tmp_path.iterdir()} == {"init.csv", "empty_diff_df.csv", "trends_data_a.csv"}


@pytest.mark.parametrize("implementation", ["both", "all", ["blended", "region"]])
def test_ways_to_ask_for_both_implementations(implementation, tmp_path):
    create_init_csv(["a", "b", "c"], "2000", "2004", ["2002", "2003", "control"], filepath=tmp_path)
    table = create_diff_df(tmp_path / "init.csv", "yyyy", "year", implementation=implementation, filepath=tmp_path)
    assert set(table["implementation"]) == {"blended;region"}
