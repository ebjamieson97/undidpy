"""Difference-in-differences with unpoolable data (UN-DID).

The silos' data stay where they are: every silo only shares summary statistics in CSV files. The steps are:

1. `create_init_csv` and `create_diff_df` create the CSV file that is sent to every silo.
2. `undid_stage_two` is run by every silo on its own data.
3. `undid_stage_three` combines the CSV files of all silos into ATTs with standard errors and p-values.

The estimator is that of Karim, Webb, Austin & Strumpf (2026), "Difference-in-Differences with Unpoolable Data",
https://arxiv.org/abs/2403.15910.
"""

from ._messages import UndidError, UndidWarning
from .periods import undid_date_formats
from .results import UndidResult, UndidSpecs
from .stage_one import create_diff_df, create_init_csv
from .stage_three import undid_stage_three
from .stage_two import StageTwoResult, undid_stage_two

__version__ = "1.0.0"

__all__ = ["StageTwoResult", "UndidError", "UndidResult", "UndidSpecs", "UndidWarning", "create_diff_df", "create_init_csv",
           "undid_date_formats", "undid_stage_three", "undid_stage_two"]
