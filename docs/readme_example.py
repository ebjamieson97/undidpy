# Runs the example of the README and saves its figures. Usage: python docs/readme_example.py [merit.csv]
# The files of the silos go to a temporary folder.

import os
import sys
import tempfile
from pathlib import Path

import matplotlib
import pandas as pd

from undidpy import create_diff_df, create_init_csv, undid_stage_three, undid_stage_two

matplotlib.use("Agg")
FIGURES = Path(__file__).parent.resolve() / "figures"
FIGURES.mkdir(exist_ok=True)
SOURCE = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else (
    "https://raw.githubusercontent.com/ebjamieson97/DiDInt.jl/main/test/data/merit.csv")

with tempfile.TemporaryDirectory() as folder:
    os.chdir(folder)
    treated = {71: 1991, 58: 1993, 64: 1996, 59: 1997, 85: 1997, 57: 1998, 72: 1998, 61: 1999, 34: 2000, 88: 2000}
    controls = [11, 12, 13, 14, 15, 16, 21, 22, 23, 31, 32, 33, 35]
    silos = [*treated, *controls]

    init = create_init_csv(silo_names=silos, start_times=1989, end_times=2000,
                           treatment_times=[treated.get(silo, "control") for silo in silos], filepath=".")
    print(init.head(3))
    create_diff_df("init.csv", date_format="yyyy", freq="year", covariates=["asian", "black", "male"], filepath=".")

    merit = pd.read_csv(SOURCE)
    for silo in silos:
        silo_data = merit[merit["state"] == silo]
        stage_two = undid_stage_two("empty_diff_df.csv", silo, silo_data, time_column="year", outcome_column="coll",
                                    filepath=".")
        if silo == 71:
            print(stage_two.trends_data[["silo_name", "treatment_time", "time", "mean_outcome", "lambda_covariates", "n"]].head(3))

    result = undid_stage_three(".", covariates=True, seed=1234)
    print(result)
    print(result.att_rt.head(3).to_string())
    print(result.coef(), result.stderror(type="jackknife"), result.specs.nperm, sep="\n")
    result.plot("conditional2", treated_silos=[71, 58, 64]).savefig(FIGURES / "conditional2.png", dpi=110)
    result.plot("event", event_window=(-5, 5)).savefig(FIGURES / "event.png", dpi=110)
    result.plot().savefig(FIGURES / "conditional.png", dpi=110)
    policies = {silo: "A" if silo in (71, 58, 64, 59) else "B" for silo in treated}
    print(undid_stage_three(".", agg="policy", treated_policies=policies, combine_policies=True, covariates=True, seed=1234))
    os.chdir(FIGURES)
