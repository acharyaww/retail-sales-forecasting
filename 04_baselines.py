"""
Phase 4 — Baseline Models
Retail client (2025)
APPM/STAT 4720/5720 Forecasting Tutorial
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
from statsmodels.tsa.arima.model import ARIMA

from build_features_util import build_features

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ── Global style ──────────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "grid.color": "gray",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# ── Load and split ────────────────────────────────────────────────────────────

dept = pd.read_csv("data/sales_daily_by_dept.csv", parse_dates=["date"])
feat = build_features(dept, "net_sales")

train_mask = feat["date"] <= "2025-10-31"
test_mask = feat["date"] >= "2025-11-01"

train = feat[train_mask].copy()
test = feat[test_mask].copy()

print("=" * 70)
print("  PHASE 4 — BASELINE MODELS")
print("=" * 70)
print(f"\n  Train: {train['date'].min().date()} to {train['date'].max().date()} ({len(train)} days)")
print(f"  Test:  {test['date'].min().date()} to {test['date'].max().date()} ({len(test)} days)")


# ── Metric functions ──────────────────────────────────────────────────────────

def mae(y, yhat):
    return np.mean(np.abs(y - yhat))

def rmse(y, yhat):
    return np.sqrt(np.mean((y - yhat) ** 2))

def smape(y, yhat):
    return 200 * np.mean(np.abs(y - yhat) / (np.abs(y) + np.abs(yhat)))


# ── Baseline models ──────────────────────────────────────────────────────────

y_test = test["target"].values
dates_test = test["date"].values

results = {}

# (a) Naive: predict yesterday's value
pred_naive = test["lag_1"].values
results["Naive (lag_1)"] = pred_naive

# (b) Seasonal naive: predict same weekday last week
pred_seasonal = test["lag_7"].values
results["Seasonal Naive (lag_7)"] = pred_seasonal

# (c) 7-day moving average
pred_ma7 = test["roll_mean_7"].values
results["7-Day Moving Avg"] = pred_ma7

# (d) ARIMA(7,1,1)
print(f"\n{'─' * 70}")
print("  FITTING ARIMA(7,1,1)...")
print(f"{'─' * 70}")

train_series = dept.set_index("date")["net_sales"]
train_arima = train_series[:"2025-10-31"]
test_arima = train_series["2025-11-01":]

arima_model = ARIMA(train_arima, order=(7, 1, 1))
arima_fit = arima_model.fit()
print(arima_fit.summary())

pred_arima = arima_fit.forecast(steps=len(test_arima))
pred_arima = pred_arima.values

# Align ARIMA predictions with test set (test may have fewer rows due to feature NaN dropout)
# The test set from build_features starts at the same date as test_arima
pred_arima_aligned = pred_arima[:len(y_test)]
results["ARIMA(7,1,1)"] = pred_arima_aligned

# ── Evaluation table ──────────────────────────────────────────────────────────

print(f"\n{'─' * 70}")
print("  BASELINE MODEL COMPARISON (Test Set: Nov–Dec 2025)")
print(f"{'─' * 70}")
print(f"\n  {'Model':<24s}  {'MAE':>10s}  {'RMSE':>10s}  {'sMAPE':>8s}")
print(f"  {'─' * 24}  {'─' * 10}  {'─' * 10}  {'─' * 8}")

for name, pred in results.items():
    m = mae(y_test, pred)
    r = rmse(y_test, pred)
    s = smape(y_test, pred)
    print(f"  {name:<24s}  ${m:>9,.2f}  ${r:>9,.2f}  {s:>7.2f}%")

# ── Figure 4 ──────────────────────────────────────────────────────────────────

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), gridspec_kw={"height_ratios": [2, 1]})

# Top: actual vs forecasts
ax1.plot(dates_test, y_test, color="black", linewidth=1.5, label="Actual", zorder=5)
styles = [
    ("Naive", ":", "gray", 0.8),
    ("Seasonal Naive", "-.", "gray", 1.0),
    ("7-Day MA", "--", "dimgray", 1.0),
    ("ARIMA(7,1,1)", "-", "gray", 1.5),
]
for (label, ls, color, lw), (name, pred) in zip(styles, results.items()):
    ax1.plot(dates_test, pred, linestyle=ls, color=color, linewidth=lw, label=label)

ax1.set_ylabel("Net Sales ($)")
ax1.set_title("Baseline Forecasts vs Actual — Nov–Dec 2025", fontsize=12, fontweight="bold")
ax1.legend(loc="upper left", fontsize=8, framealpha=0.9)
ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
ax1.tick_params(axis="x", rotation=30)

# Bottom: ARIMA residuals
residuals = y_test - pred_arima_aligned
ax2.bar(dates_test, residuals, color="gray", edgecolor="black", linewidth=0.3, width=0.8)
ax2.axhline(0, color="black", linewidth=0.8)
ax2.set_ylabel("Residual ($)")
ax2.set_title("ARIMA(7,1,1) Residuals", fontsize=11, fontweight="bold")
ax2.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
ax2.tick_params(axis="x", rotation=30)

fig.tight_layout()
fig.savefig("figures/fig4_baseline_forecasts.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved → figures/fig4_baseline_forecasts.png")

print(f"\n{'=' * 70}")
print("  BASELINE EVALUATION COMPLETE")
print(f"{'=' * 70}\n")
