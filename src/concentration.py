from __future__ import annotations

import numpy as np
import pandas as pd


METRIC_COLUMNS = [
    "hhi",
    "effective_number_of_assets",
    "max_weight",
    "top_3_weight",
]


def calculate_concentration(weights: pd.DataFrame) -> pd.DataFrame:
    """Calculate monthly portfolio concentration from long-form weight records.

    Required columns: date, portfolio, and one or more asset-weight columns.
    HHI is the sum of squared asset weights; effective number is 1 / HHI.
    """
    required = {"date", "portfolio"}
    missing = required - set(weights.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    asset_columns = [
        column for column in weights.columns
        if column not in {"date", "portfolio", "turnover"}
    ]
    if not asset_columns:
        raise ValueError("At least one asset-weight column is required.")

    records = weights.copy()
    values = records[asset_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Asset weights must be finite.")
    if (values < -1e-8).any():
        raise ValueError("Concentration analysis expects long-only weights.")
    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Each portfolio's asset weights must sum to 1.")

    records[asset_columns] = np.clip(values, 0.0, None)
    rows = []
    for _, row in records.iterrows():
        w = row[asset_columns].to_numpy(dtype=float)
        ordered = np.sort(w)[::-1]
        hhi = float(np.sum(w ** 2))
        rows.append({
            "date": row["date"],
            "portfolio": row["portfolio"],
            "hhi": hhi,
            "effective_number_of_assets": 1.0 / hhi if hhi > 0 else np.nan,
            "max_weight": float(ordered[0]),
            "top_3_weight": float(ordered[:3].sum()),
        })
    return pd.DataFrame(rows)


def summarize_concentration(monthly: pd.DataFrame) -> pd.DataFrame:
    """Summarize average, median, and maximum concentration by portfolio."""
    required = {"portfolio", *METRIC_COLUMNS}
    missing = required - set(monthly.columns)
    if missing:
        raise ValueError(f"Missing concentration columns: {sorted(missing)}")

    summary = monthly.groupby("portfolio")[METRIC_COLUMNS].agg(
        ["mean", "median", "max"]
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary
