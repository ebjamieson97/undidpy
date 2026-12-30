# Compares the CSV files, warnings and results with those of undidR 4.0.0 for 20 simulated datasets with small and missing cells,
# collinear covariates, and daily, monthly and yearly dates

import csv
import warnings

import numpy as np
import pandas as pd
import pytest
from helpers import REFERENCE

import undidpy
from undidpy import staggered_adoption


def read(name):
    return pd.read_csv(REFERENCE / f"{name}.csv", dtype=str, keep_default_na=False)


CASES, CALLS, MESSAGES, RESULTS = read("cases"), read("calls"), read("messages"), read("results")


def number(text):
    return np.nan if text in ("", "NA", "NaN") else float(text)


def same_values(ours, expected):

    # Both are strings: equal as text, or as numbers
    if ours == expected:
        return True
    try:
        return np.isclose(number(ours), number(expected), rtol=1e-8, atol=1e-10, equal_nan=True)
    except ValueError:
        return False


def run(function, case, step, **arguments):

    # Runs a stage, and checks that it gives as many warnings as undidR, or that both give an error
    expected = MESSAGES.loc[(MESSAGES["case"] == case) & (MESSAGES["step"] == step), "message"].str[0].tolist()
    with warnings.catch_warnings(record=True) as given:
        warnings.simplefilter("always")
        try:
            result, error = function(**arguments), False
        except undidpy.UndidError:
            result, error = None, True
    assert all(message.category is undidpy.UndidWarning for message in given)
    assert (len(given), error) == (expected.count("W"), "E" in expected), step
    return result


def check_files(folder, reference):
    for path in reference.glob("*.csv"):
        if path.name in ("data.csv", "init.csv") or path.name.startswith("uniform_"):
            continue
        with open(path, encoding="utf-8") as file, open(folder / path.name, encoding="utf-8") as ours:
            expected, table = list(csv.reader(file)), list(csv.reader(ours))
        assert table[0] == expected[0] and len(table) == len(expected), path.name
        for row, expected_row in zip(table[1:], expected[1:]):
            assert all(same_values(a, b) for a, b in zip(row, expected_row)), path.name


def check_results(result, case, call):
    names = {"weights": "weight"}
    for row in RESULTS[(RESULTS["case"] == case) & (RESULTS["call"] == call)].itertuples():
        if row.table == "specs":
            ours = str(getattr(result.specs, {"weighting": "weights"}.get(row.column, row.column)))
        else:
            table = {"agg": result.agg, "sub": result.sub, "att_rt": result.att_rt}[row.table]
            column = names.get(row.column, row.column)
            if column not in table.columns:
                assert row.value in ("NA", ""), (row.table, column)
                continue
            ours = str(table[column].iloc[int(row.row) - 1])
            if column == "group":
                continue
        assert same_values("NA" if ours == "nan" else ours, row.value), (call, row.table, row.label, row.column)


@pytest.mark.parametrize("case", CASES.to_dict("records"), ids=CASES["case"])
def test_same_as_undidr(case, tmp_path, monkeypatch):
    name = case["case"]
    folder = REFERENCE / name
    diff_df = run(undidpy.create_diff_df, name, "diff", init_filepath=folder / "init.csv", date_format=case["date_format"],
                  freq=case["freq"], covariates=case["covariates"].split() or None, freq_multiplier=int(case["mult"]) or None,
                  weights=case["weights"], implementation=case["implementation"], filepath=tmp_path)
    if diff_df is None:
        return
    text = {"silo": str, "time": str}
    blank = {column: ["", "NA"] for column in ("x1", "x3", "x4", "y")}
    data = pd.read_csv(folder / "data.csv", dtype=text, keep_default_na=False, na_values=blank)
    for silo in diff_df["silo_name"].unique():
        run(undidpy.undid_stage_two, name, f"two {silo}", empty_diff_filepath=tmp_path / "empty_diff_df.csv", silo_name=silo,
            silo_df=data[data["silo"] == silo], time_column="time", outcome_column="y", silo_date_format=case["date_format"],
            filepath=tmp_path, anonymize_weights=case["anonymize"] != "0", anonymize_size=max(1, int(case["anonymize"])),
            factor=case["factor"].split() or None)
    check_files(tmp_path, folder)

    for call in CALLS[CALLS["case"] == name].to_dict("records"):
        # The random numbers of undidR for the choice of a treated silo's stand-in
        random = folder / f"uniform_{call['call']}.csv"
        if random.exists():
            values = np.loadtxt(random, skiprows=1, ndmin=1)
            monkeypatch.setattr(staggered_adoption, "uniforms",
                                lambda rng, rows, columns, values=values: values[:rows * columns].reshape(columns, rows).T)
        policies = dict(pair.split("=") for pair in call["policies"].split("|")) if call["policies"] else None
        result = run(undidpy.undid_stage_three, name, f"three {call['call']}", dir_path=tmp_path, agg=call["agg"],
                     weights=call["weights"], covariates=call["covariates"] == "TRUE", notyet=call["notyet"] == "TRUE",
                     nperm=int(float(call["nperm"])), verbose=None, hc=int(call["hc"]), ri_kernel_cutoff=float(call["cutoff"]),
                     implementation=call["implementation"] or None, treated_policies=policies,
                     combine_policies=call["combine"] == "TRUE", policy_weighting=call["policy_weighting"],
                     omit=call["omit"].split("|") if call["omit"] else None)
        if result is not None:
            check_results(result, name, call["call"])
