# Shared by the tests

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parent / "data"
STAGGERED, COMMON, REFERENCE = DATA / "staggered", DATA / "common", DATA / "reference"

# The merit data in tests/data: the first treated year of the treated states
TREATED = {"71": "1991", "58": "1993", "64": "1996", "59": "1997", "85": "1997", "57": "1998"}


def panel(silos="abc", years=range(2000, 2008), per_year=40, seed=1):

    # Simulated data with 40 observations of each silo in each year
    rng = np.random.default_rng(seed)
    data = pd.DataFrame([(silo, year) for silo in silos for year in years for _ in range(per_year)], columns=["silo", "year"])
    data["x1"] = rng.normal(size=len(data))
    data["group"] = rng.integers(1, 4, size=len(data))
    data["y"] = 0.5 * data["x1"] + 0.2 * data["group"] + 0.1 * (data["year"] - 2000) + rng.normal(size=len(data))
    return data
