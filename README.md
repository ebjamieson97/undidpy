# undidpy

Difference-in-differences with unpoolable data (UN-DID).

**undidpy** estimates the average effect of treatment on the treated (ATT) when the data of the silos (for example, provinces or
hospitals) cannot be combined. Every silo computes summary statistics on its own data and only shares those, in CSV files. The
package supports common and staggered adoption and covariates, and reports heteroskedasticity-robust and jackknife standard errors
and randomization inference p-values. See [Karim, Webb, Austin & Strumpf (2026)](https://arxiv.org/abs/2403.15910).

It gives the same results as the R package [undidR](https://github.com/ebjamieson97/undidR) (version 4.0.0 or later) and the Stata
package [undid](https://github.com/ebjamieson97/undid) (version 3.0.0 or later). The CSV files are the same as well, so one silo can
use Python and another one R or Stata.

## Installation

```
pip install "undidpy[plot]"
```

The `plot` extra installs Matplotlib, which is only needed for the plots. The package needs Python 3.10 or later.

## The three stages

| Stage | Who | Function | Creates |
|---|---|---|---|
| One | the coordinator | `create_init_csv()` | `init.csv` |
| One | the coordinator | `create_diff_df()` | `empty_diff_df.csv`, which is sent to every silo |
| Two | every silo | `undid_stage_two()` | `filled_diff_df_{silo}.csv` and `trends_data_{silo}.csv`, which are sent back |
| Three | the coordinator | `undid_stage_three()` | the results |

Files are saved in a temporary folder unless `filepath` gives another one. The example uses the current folder, `filepath="."`.

The example uses individual-level data on college attendance in U.S. states, some of which adopted a merit scholarship. Every state
is a silo.

### Stage one: create the file for the silos

```python
from undidpy import create_diff_df, create_init_csv, undid_stage_three, undid_stage_two

treated = {71: 1991, 58: 1993, 64: 1996, 59: 1997, 85: 1997, 57: 1998, 72: 1998, 61: 1999, 34: 2000, 88: 2000}
controls = [11, 12, 13, 14, 15, 16, 21, 22, 23, 31, 32, 33, 35]
silos = [*treated, *controls]

init = create_init_csv(
    silo_names=silos,
    start_times=1989,
    end_times=2000,
    treatment_times=[treated.get(silo, "control") for silo in silos],
    filepath=".",
)
create_diff_df("init.csv", date_format="yyyy", freq="year", covariates=["asian", "black", "male"], filepath=".")
init.head(3)
```

```text
  silo_name start_time end_time treatment_time
0        71       1989     2000           1991
1        58       1989     2000           1993
2        64       1989     2000           1996
```

All dates in the `init.csv` must have the same format. `undid_date_formats()` lists the formats that can be used.

`create_diff_df()` has the argument `implementation`, which sets how covariates enter under staggered adoption:

- `"blended"` (the default): every silo estimates the effects of the covariates separately for each pair of periods.
- `"region"`: every silo estimates one effect per covariate from all of its periods. The results are the same as those of
  `ccc="region"` in [didintpy](https://github.com/ebjamieson97/didintpy). Every silo then only creates its trends data file.
- `"both"`: every silo computes both, and the choice is made in stage three.

### Stage two: every silo runs this on its own data

A real silo runs `undid_stage_two()` once. Here, a loop does it for all of them.

```python
import pandas as pd

merit = pd.read_csv("https://raw.githubusercontent.com/ebjamieson97/DiDInt.jl/main/test/data/merit.csv")
for silo in silos:
    silo_data = merit[merit["state"] == silo]
    undid_stage_two("empty_diff_df.csv", silo, silo_data, time_column="year", outcome_column="coll", filepath=".")
```

The time column can have dates, years as numbers, or strings (then also give `silo_date_format`). Covariates that are not numbers are
turned into dummy variables. For numbers that stand for categories, use `factor`, such as `factor=["educ"]`. With
`anonymize_weights=True`, the numbers of observations are rounded to multiples of `anonymize_size`.

Under common adoption, every silo only creates its trends data file. This is all that stage three needs.

### Stage three: compute the results

```python
result = undid_stage_three(".", covariates=True, seed=1234)
print(result)
```

```text
UNDID results
  Adoption:        staggered
  Aggregation:     cohort
  Weights:         both
  Covariates:      asian, black, male
  Implementation:  blended
  Controls:        never-treated silos
  Periods:         1 year, from 1989 to 2000
  Standard errors: HC1
  Permutations:    999

                    ATT        SE   p-value  Jackknife SE  Jackknife p-value  RI p-value
----------------------------------------------------------------------------------------
Aggregate ATT    0.0448    0.0156    0.0283        0.0201             0.0363      0.0650

Treatment Time       ATT        SE   p-value  Jackknife SE  Jackknife p-value  RI p-value    Weight
---------------------------------------------------------------------------------------------------
1991              0.0220    0.0241    0.3846                                       0.6410    0.2018
1993              0.0317    0.0119    0.0321                                       0.6440    0.1915
1996              0.0222    0.0296    0.4937                                       0.7430    0.0757
1997              0.0855    0.0296    0.0235        0.0452             0.0719      0.1670    0.3211
1998              0.0219    0.0441    0.6404        0.0916             0.8134      0.7120    0.1086
1999              0.0278    0.0267    0.4867                                       0.8750    0.0355
2000              0.0278    0.0277    0.4985        0.0819             0.7373      0.7090    0.0658
```

ATT(r,t) is the effect of treatment on silo r in period t: the silo's change since the period before treatment, minus the average
change of its control silos. The other ATTs are averages of these. Under common adoption, there is only an aggregate ATT, which comes
from one regression of the mean outcomes on silo and time fixed effects.

`agg` sets how the ATT(r,t)'s are averaged:

| `agg` | One ATT for each |
|---|---|
| `"cohort"` (the default) | treatment time |
| `"region"` | treated silo |
| `"simple"` | treatment time and period |
| `"rgt"` | treated silo and period |
| `"time"` | number of periods since treatment |
| `"calendar"` | period |
| `"policy"` | policy |
| `"policy_cohort"`, `"policy_gt"`, `"policy_time"`, `"policy_calendar"` | policy, and within it as for `"cohort"`, `"simple"`, `"time"` and `"calendar"` |

The policy options are for treated silos that adopted different policies:

```python
policies = {71: "A", 58: "A", 64: "A", 59: "A", 85: "B", 57: "B", 72: "B", 61: "B", 34: "B", 88: "B"}
by_policy = undid_stage_three(".", agg="policy", treated_policies=policies, combine_policies=True, covariates=True, seed=1234)
```

See `help(undid_stage_three)` for all arguments, such as `notyet=True`, which also uses silos that are treated later as controls.

The results are pandas DataFrames:

```python
result.agg        # the aggregate ATT, or the ATT of each policy
result.sub        # the ATT of each treatment time (or silo, period, ...)
result.att_rt     # the ATT of each treated silo and period
result.specs      # the settings
result.coef()     # the ATTs as a Series; coef("sub") for the subaggregate ones
result.stderror(type="jackknife")
```

### Same results as didintpy

If the data can be pooled, `didint()` from [didintpy](https://github.com/ebjamieson97/didintpy) can be used instead. With
`implementation="region"`, undidpy gives the same results as `didint()` with `ccc="region"`, although no silo shares its data. This
example repeats [the first example of didintpy](https://github.com/ebjamieson97/didintpy/blob/main/docs/examples.md#running-didint),
which uses all 51 silos.

Here, the silos compute both implementations (`implementation="both"` in stage one), and `implementation` in stage three sets which
one is used. Run it in a new folder, because stage three reads all files of the silos in the folder.

```python
treated = {34: 2000, 57: 1998, 58: 1993, 59: 1997, 61: 1999, 64: 1996, 71: 1991, 72: 1998, 85: 1997, 88: 2000}
silos = merit["state"].unique()

create_init_csv(silos, 1989, 2000, [treated.get(silo, "control") for silo in silos], filepath=".")
create_diff_df("init.csv", "yyyy", "year", covariates=["male", "asian", "black"], implementation="both", filepath=".")
for silo in silos:
    undid_stage_two("empty_diff_df.csv", silo, merit[merit["state"] == silo], "year", "coll", filepath=".")

result = undid_stage_three(".", covariates=True, implementation="region", nperm=399, seed=1234)
print(result)
```

```text
UNDID results
  Adoption:        staggered
  Aggregation:     cohort
  Weights:         both
  Covariates:      male, asian, black
  Implementation:  region
  Controls:        never-treated silos
  Periods:         1 year, from 1989 to 2000
  Standard errors: HC1
  Permutations:    399

                    ATT        SE   p-value  Jackknife SE  Jackknife p-value  RI p-value
----------------------------------------------------------------------------------------
Aggregate ATT    0.0462    0.0077    0.0010        0.0124             0.0005      0.1325

Treatment Time       ATT        SE   p-value  Jackknife SE  Jackknife p-value  RI p-value    Weight
---------------------------------------------------------------------------------------------------
1991              0.0553    0.0222    0.0343                                       0.4775    0.2018
1993              0.0504    0.0162    0.0169                                       0.5450    0.1915
1996              0.0424    0.0256    0.1725                                       0.5450    0.0757
1997              0.0607    0.0236    0.0370        0.0329             0.0708      0.2675    0.3211
1998              0.0398    0.0407    0.3725        0.0813             0.6266      0.5875    0.1086
1999              0.0017    0.0035    0.7073                                       0.9750    0.0355
2000             -0.0253    0.0333    0.5862        0.0971             0.7953      0.7750    0.0658
```

The estimates and standard errors are those in the didintpy example, also for each treatment time. The RI p-values differ a little,
because the two packages draw different permutations.

| | ATT | Standard error | Jackknife standard error |
|---|---|---|---|
| `didint()` with `ccc="region"` | 0.0462414 | 0.0076988 | 0.0123516 |
| `undid_stage_three()` with `implementation="region"` | 0.0462414 | 0.0076988 | 0.0123516 |

`implementation="blended"` uses the same files and gives an aggregate ATT of 0.0429.

## Plots

`result.plot()` draws three kinds of plots. Each returns a Matplotlib figure. With covariates, the plots show covariate-adjusted
outcomes.

**Parallel trends**: the mean outcome of every silo.

```python
result.plot()
```

![Parallel trends plot](https://raw.githubusercontent.com/ebjamieson97/undidpy/main/docs/figures/conditional.png)

**Changes since the pre-treatment period**: every treated silo next to its control silos (only for staggered adoption). If the trends
were parallel, the lines should be close to each other before treatment.

```python
result.plot("conditional2", treated_silos=[71, 58, 64])
```

![Changes since the pre-treatment period](https://raw.githubusercontent.com/ebjamieson97/undidpy/main/docs/figures/conditional2.png)

**Event study**: the mean outcome of the treated silos by period relative to treatment. Confidence intervals are only drawn for
estimates from at least three silos.

```python
result.plot("event", event_window=(-5, 5))
```

![Event study plot](https://raw.githubusercontent.com/ebjamieson97/undidpy/main/docs/figures/event.png)

## References

- Karim, S., Webb, M. D., Austin, N., & Strumpf, E. (2026). [Difference-in-Differences with Unpoolable
  Data](https://arxiv.org/abs/2403.15910).
- Karim, S., & Webb, M. D. (2026). [Good Controls Gone Bad: Difference-in-Differences with
  Covariates](https://arxiv.org/abs/2412.14447).
- MacKinnon, J. G., & Webb, M. D. (2020). [Randomization inference for difference-in-differences with few treated
  clusters](https://doi.org/10.1016/j.jeconom.2020.04.024). *Journal of Econometrics*.
