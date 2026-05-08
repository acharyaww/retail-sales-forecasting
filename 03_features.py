"""
Phase 3 — Feature Engineering
Retail client (2025)
APPM/STAT 4720/5720 Forecasting Tutorial

Feature design follows Montero-Manso & Hyndman (2021), who demonstrate that
combining diverse feature sets — lags, rolling statistics, and calendar
indicators — into a meta-learning framework consistently outperforms
single-method forecasters. Their FFORMA approach weights models based on
time-series features; we adopt the same feature categories here so our
models can capture:

  Lag features (lag_1, lag_2, lag_7, lag_14):
    Autoregressive memory at multiple horizons. lag_1/lag_2 capture short-term
    momentum; lag_7 captures weekly periodicity; lag_14 captures biweekly
    patterns (e.g., pay cycles).

  Rolling statistics (roll_mean_7, roll_mean_30, roll_std_7):
    Smooth out daily noise to reveal local trend (7-day mean), medium-term
    trend (30-day mean), and local volatility (7-day std). These act as
    regime indicators — high std signals holiday/event periods.

  Calendar features (dow, month, is_weekend, is_friday, is_saturday):
    Encode the strong day-of-week and seasonal effects found in Phase 2.
    Friday and Saturday get dedicated indicators given their outsized
    contribution to weekly revenue (EDA showed +57% Friday vs Monday).

  Holiday indicator (is_holiday):
    Binary flag for major US/Colorado holidays and holiday eves. Liquor
    stores see demand spikes of 2-5x on these dates (Phase 1 outliers:
    Jul 4, Dec 24, Dec 31).

  Interaction (weekend_x_rollmean7):
    Captures the insight that weekend effects are amplified during
    high-trend periods (e.g., summer weekends vs winter weekends).
"""

import pandas as pd
import numpy as np


HOLIDAYS_2025 = [
    "2025-01-01",  # New Year's Day
    "2025-02-14",  # Valentine's Day
    "2025-03-17",  # St. Patrick's Day
    "2025-05-26",  # Memorial Day
    "2025-07-04",  # Independence Day
    "2025-09-01",  # Labor Day
    "2025-10-31",  # Halloween
    "2025-11-27",  # Thanksgiving
    "2025-12-24",  # Christmas Eve
    "2025-12-25",  # Christmas Day
    "2025-12-31",  # New Year's Eve
]
HOLIDAYS_2025 = pd.to_datetime(HOLIDAYS_2025)


def build_features(df, target_col):
    """
    Build a feature matrix for a given target column.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a 'date' column and the specified target column.
    target_col : str
        Name of the column to forecast (e.g., 'net_sales', 'est_beer').

    Returns
    -------
    pd.DataFrame
        Feature matrix with target column, all engineered features,
        and the date column. Rows with NaN from lagging/rolling are dropped.
    """
    feat = pd.DataFrame()
    feat["date"] = df["date"]
    feat["target"] = df[target_col].values

    y = df[target_col]

    # Lag features
    for lag in [1, 2, 7, 14]:
        feat[f"lag_{lag}"] = y.shift(lag).values

    # Rolling features
    feat["roll_mean_7"] = y.rolling(7).mean().values
    feat["roll_mean_30"] = y.rolling(30).mean().values
    feat["roll_std_7"] = y.rolling(7).std().values

    # Calendar features
    feat["dow"] = df["date"].dt.dayofweek.values
    feat["month"] = df["date"].dt.month.values
    feat["is_weekend"] = df["is_weekend"].values
    feat["is_friday"] = (df["date"].dt.dayofweek == 4).astype(int).values
    feat["is_saturday"] = (df["date"].dt.dayofweek == 5).astype(int).values

    # Holiday indicator
    feat["is_holiday"] = df["date"].isin(HOLIDAYS_2025).astype(int).values

    # Interaction: weekend effect × recent trend level
    feat["weekend_x_rollmean7"] = feat["is_weekend"] * feat["roll_mean_7"]

    # Drop rows with NaN from lags/rolling (first 30 days)
    feat = feat.dropna().reset_index(drop=True)

    return feat


# ── Main execution ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    dept = pd.read_csv("data/sales_daily_by_dept.csv", parse_dates=["date"])

    targets = {
        "net_sales": "net_sales",
        "est_beer": "est_beer",
        "est_liquor": "est_liquor",
        "est_cigarettes": "est_cigarettes",
    }

    print("=" * 70)
    print("  PHASE 3 — FEATURE ENGINEERING")
    print("=" * 70)

    for name, col in targets.items():
        feat = build_features(dept, col)

        # Save to CSV
        out_path = f"data/features/features_{name}.csv"
        feat.to_csv(out_path, index=False)

        # Print shape and preview
        print(f"\n{'─' * 70}")
        print(f"  {name.upper()}")
        print(f"{'─' * 70}")
        print(f"  Shape: {feat.shape[0]} rows × {feat.shape[1]} columns")
        print(f"  Columns: {list(feat.columns)}\n")
        print(feat.head().to_string(index=False))

        # Correlation with target
        feature_cols = [c for c in feat.columns if c not in ("date", "target")]
        corr = feat[feature_cols].corrwith(feat["target"]).sort_values(ascending=False)

        print(f"\n  Correlation with {name}:")
        for fname, r in corr.items():
            bar = "█" * int(abs(r) * 30)
            sign = "+" if r >= 0 else "−"
            print(f"    {fname:24s}  {sign}{abs(r):.3f}  {bar}")

    print(f"\n{'=' * 70}")
    print("  Feature matrices saved to data/features/")
    print(f"{'=' * 70}\n")
