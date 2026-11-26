#!/usr/bin/env python3
"""
crop_optimal_values.py - Build per-crop reference tables from *Crop_recommendation.csv*.

For every crop label, the script computes the first and third quartile (Q1, Q3)
and the median of each numeric feature. The app shows ``optimal_ranges.csv`` as
the "Optimal Values for Parameters" table.

Output files (written to ``prediction_model/data/``)
---------------------------------------------------
1. **optimal_ranges_long.csv**  - long format: label | Q1 | Q3 | parameter
2. **optimal_values_long.csv**  - long format: label | opt_value (median) | parameter
3. **optimal_ranges.csv**       - wide table with a two-level header:
   * rows = crop (label)
   * upper column level = feature
   * lower column level = Q1 / Q3
4. **optimal_values.csv**       - wide table of medians (crop x feature)

Usage (from the repository root, no arguments required)
-------------------------------------------------------
```bash
python prediction_model/crop_optimal_values.py
```
"""

import pandas as pd
import numpy as np
from pathlib import Path
# Fixed constants
DATA_FILE = Path("prediction_model", "data", "Crop_recommendation.csv")
FRUIT_COL = "label"
LOWER_PCT = 0.25  # 25th percentile -> Q1
UPPER_PCT = 0.75  # 75th percentile -> Q3

# Output files
OUT_RANGES_LONG = Path("prediction_model", "data", "optimal_ranges_long.csv")
OUT_VALUES_LONG = Path("prediction_model", "data", "optimal_values_long.csv")
OUT_RANGES_WIDE = Path("prediction_model", "data", "optimal_ranges.csv")   # Q1 and Q3 combined
OUT_VALUES_WIDE = Path("prediction_model", "data", "optimal_values.csv")
# Column names for the percentiles
LOW_COL = "Q1"
HIGH_COL = "Q3"

FEATURE_ORDER = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
def main() -> None:
    df = pd.read_csv(DATA_FILE)

    # Numeric feature columns
    factor_cols = [c for c in df.select_dtypes(include=[np.number]).columns]

    range_frames, value_frames = [], []

    # Build the long format per crop
    for fruit, sub in df.groupby(FRUIT_COL):
        # 25th and 75th percentile -> Q1 / Q3
        quant = sub[factor_cols].quantile([LOWER_PCT, UPPER_PCT]).T
        quant.columns = [LOW_COL, HIGH_COL]  # Q1 before Q3 on purpose.
        quant.insert(0, FRUIT_COL, fruit)
        quant["parameter"] = quant.index
        range_frames.append(quant)

        # Median -> opt_value
        med = sub[factor_cols].median().to_frame(name="opt_value")
        med.insert(0, FRUIT_COL, fruit)
        med["parameter"] = med.index
        value_frames.append(med)

    # Long-format data frames
    range_long = pd.concat(range_frames, ignore_index=True)
    values_long = pd.concat(value_frames, ignore_index=True)

    # --- Wide tables ---
    # Median table
    values_piv = values_long.pivot(index=FRUIT_COL, columns="parameter", values="opt_value")

    # Quartile table with a two-level header (feature -> Q1 / Q3)
    melt = range_long.melt(
        id_vars=[FRUIT_COL, "parameter"],
        value_vars=[LOW_COL, HIGH_COL],
        var_name="metric",
        value_name="value",
    )

    # Fix the column order
    metric_order  = pd.CategoricalDtype([LOW_COL, HIGH_COL], ordered=True)
    param_order   = pd.CategoricalDtype(FEATURE_ORDER, ordered=True)
    melt["metric"]    = melt["metric"].astype(metric_order)
    melt["parameter"] = melt["parameter"].astype(param_order)

    ranges_wide = melt.pivot_table(
        index=FRUIT_COL,
        columns=["parameter", "metric"],
        values="value",
    ).sort_index(axis=1, level=[0, 1])

    # --- Write files ---
    range_long.to_csv(OUT_RANGES_LONG, index=False)
    values_long.to_csv(OUT_VALUES_LONG, index=False)
    ranges_wide.to_csv(OUT_RANGES_WIDE)
    values_piv.to_csv(OUT_VALUES_WIDE)

    print(
        "Tables written: "
        f"{OUT_RANGES_LONG}, {OUT_VALUES_LONG}, {OUT_RANGES_WIDE}, {OUT_VALUES_WIDE}"
    )


if __name__ == "__main__":
    main()
