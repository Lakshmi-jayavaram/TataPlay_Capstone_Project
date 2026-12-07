from __future__ import annotations

import numpy as np
import pandas as pd


def build_subscriber_features(
    df: pd.DataFrame,
    as_of_date: str = "2026-03-31",
    model=None,
) -> pd.DataFrame:
    """Build subscriber feature rows consistently for Part B training/scoring and copilot.py."""
    _ = as_of_date
    out = df.copy().replace({None: np.nan})

    numeric_cols = [
        "tenure_months",
        "n_success_6m",
        "n_failed_6m",
        "recency_days",
        "monthly_charges",
        "arpu",
    ]
    for col in numeric_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0)

    # If your Part B feature engineering created extra ratios/flags, add them here
    # so both Part B and copilot.py execute the exact same transformations:
    if "n_failed_6m" in out.columns and "n_success_6m" in out.columns:
        total_6m = out["n_failed_6m"] + out["n_success_6m"]
        out["fail_ratio_6m"] = np.where(total_6m > 0, out["n_failed_6m"] / total_6m, 0.0)

    if model is not None and hasattr(model, "feature_names_in_"):
        expected_cols = list(model.feature_names_in_)
        for col in expected_cols:
            if col not in out.columns:
                out[col] = np.nan
        out = out[expected_cols]

    return out