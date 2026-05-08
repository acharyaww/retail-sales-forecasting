"""
Phase 5 — ML Models (Single Series)
Retail client (2025)
APPM/STAT 4720/5720 Forecasting Tutorial
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from build_features_util import build_features

warnings.filterwarnings("ignore")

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

feature_cols = [c for c in feat.columns if c not in ("date", "target")]
X_train, y_train = train[feature_cols].values, train["target"].values
X_test, y_test = test[feature_cols].values, test["target"].values
dates_test = test["date"].values

print("=" * 70)
print("  PHASE 5 — ML MODELS (SINGLE SERIES)")
print("=" * 70)
print(f"\n  Train: {train['date'].min().date()} to {train['date'].max().date()} ({len(train)} days)")
print(f"  Test:  {test['date'].min().date()} to {test['date'].max().date()} ({len(test)} days)")
print(f"  Features: {len(feature_cols)}")

# ── Metrics ───────────────────────────────────────────────────────────────────

def mae(y, yhat):
    return np.mean(np.abs(y - yhat))

def rmse(y, yhat):
    return np.sqrt(np.mean((y - yhat) ** 2))

def smape(y, yhat):
    return 200 * np.mean(np.abs(y - yhat) / (np.abs(y) + np.abs(yhat)))

# ── Baseline results (from Phase 4) ──────────────────────────────────────────

baselines = {
    "Naive (lag_1)":          test["lag_1"].values,
    "Seasonal Naive (lag_7)": test["lag_7"].values,
    "7-Day Moving Avg":       test["roll_mean_7"].values,
}

# Re-fit ARIMA for the table
from statsmodels.tsa.arima.model import ARIMA

train_series = dept.set_index("date")["net_sales"]
arima_fit = ARIMA(train_series[:"2025-10-31"], order=(7, 1, 1)).fit()
pred_arima = arima_fit.forecast(steps=len(test))[:len(y_test)].values
baselines["ARIMA(7,1,1)"] = pred_arima

# ── ML models ─────────────────────────────────────────────────────────────────

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=500, max_depth=6, min_samples_leaf=5, random_state=42,
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=400, learning_rate=0.04, max_depth=4, subsample=0.8, random_state=42,
    ),
}

ml_preds = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    ml_preds[name] = model.predict(X_test)

# ── Comparison table ──────────────────────────────────────────────────────────

print(f"\n{'─' * 70}")
print("  MODEL COMPARISON (Test Set: Nov–Dec 2025)")
print(f"{'─' * 70}")
print(f"\n  {'Model':<26s}  {'MAE':>10s}  {'RMSE':>10s}  {'sMAPE':>8s}")
print(f"  {'─' * 26}  {'─' * 10}  {'─' * 10}  {'─' * 8}")

print(f"  {'BASELINES':<26s}")
for name, pred in baselines.items():
    m, r, s = mae(y_test, pred), rmse(y_test, pred), smape(y_test, pred)
    print(f"  {name:<26s}  ${m:>9,.2f}  ${r:>9,.2f}  {s:>7.2f}%")

print(f"  {'':26s}")
print(f"  {'ML MODELS':<26s}")
for name, pred in ml_preds.items():
    m, r, s = mae(y_test, pred), rmse(y_test, pred), smape(y_test, pred)
    print(f"  {name:<26s}  ${m:>9,.2f}  ${r:>9,.2f}  {s:>7.2f}%")

# ── Feature importance (Random Forest) ────────────────────────────────────────

rf = models["Random Forest"]
importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)

print(f"\n{'─' * 70}")
print("  RANDOM FOREST FEATURE IMPORTANCE")
print(f"{'─' * 70}\n")
print(f"  {'Feature':<24s}  {'Importance':>10s}  {'Cumulative':>10s}")
print(f"  {'─' * 24}  {'─' * 10}  {'─' * 10}")

cum = 0.0
for fname, imp in importances.items():
    cum += imp
    bar = "█" * int(imp * 60)
    print(f"  {fname:<24s}  {imp:>10.4f}  {cum:>10.4f}  {bar}")

# ── Figure 5 ──────────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(14, 10))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.35, wspace=0.3)

# Panel 1: actual vs ML forecasts (top row, spans all 3 columns)
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(dates_test, y_test, color="black", linewidth=1.5, label="Actual", zorder=5)

ml_styles = [
    ("Linear Regression", ":", "gray", 1.0),
    ("Random Forest", "--", "dimgray", 1.2),
    ("Gradient Boosting", "-", "gray", 1.5),
]
for (label, ls, color, lw), (name, pred) in zip(ml_styles, ml_preds.items()):
    ax1.plot(dates_test, pred, linestyle=ls, color=color, linewidth=lw, label=label)

ax1.set_ylabel("Net Sales ($)")
ax1.set_title("ML Model Forecasts vs Actual — Nov–Dec 2025", fontsize=12, fontweight="bold")
ax1.legend(loc="upper left", fontsize=8, framealpha=0.9)
ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
ax1.tick_params(axis="x", rotation=30)

# Panel 2: feature importance horizontal bars (bottom-left)
ax2 = fig.add_subplot(gs[1, 0])
imp_sorted = importances.sort_values(ascending=True)
y_pos = range(len(imp_sorted))
ax2.barh(y_pos, imp_sorted.values, color="gray", edgecolor="black", linewidth=0.5)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(imp_sorted.index, fontsize=8)
ax2.set_xlabel("Importance")
ax2.set_title("RF Feature Importance", fontsize=11, fontweight="bold")

# Panel 3: predicted vs actual scatter (bottom-center and bottom-right)
scatter_models = [
    ("Linear Regression", ml_preds["Linear Regression"]),
    ("Random Forest", ml_preds["Random Forest"]),
    ("Gradient Boosting", ml_preds["Gradient Boosting"]),
]

for idx, (name, pred) in enumerate(scatter_models):
    ax = fig.add_subplot(gs[1, idx]) if idx > 0 else ax2  # ax2 already used for importance
    if idx == 0:
        # Replace: use the remaining two grid slots for scatter
        continue

    ax.scatter(y_test, pred, color="gray", edgecolor="black", s=25, linewidth=0.5, alpha=0.8)
    lims = [min(y_test.min(), pred.min()) - 200, max(y_test.max(), pred.max()) + 200]
    ax.plot(lims, lims, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Actual ($)")
    ax.set_ylabel("Predicted ($)")
    ax.set_title(name, fontsize=10, fontweight="bold")
    ax.set_aspect("equal")
    r2 = 1 - np.sum((y_test - pred) ** 2) / np.sum((y_test - y_test.mean()) ** 2)
    ax.text(0.05, 0.92, f"R² = {r2:.3f}", transform=ax.transAxes, fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray"))

# Redo layout: importance gets col 0, scatters get cols 1-2
# Need to add the missing Linear Regression scatter — restructure bottom row
plt.close(fig)

# ── Rebuild figure with proper 2×3 layout ─────────────────────────────────────

fig = plt.figure(figsize=(14, 10))

# Top row: forecasts (spans all 3 columns)
ax_top = fig.add_axes([0.06, 0.55, 0.90, 0.38])
ax_top.plot(dates_test, y_test, color="black", linewidth=1.5, label="Actual", zorder=5)
for (label, ls, color, lw), (name, pred) in zip(ml_styles, ml_preds.items()):
    ax_top.plot(dates_test, pred, linestyle=ls, color=color, linewidth=lw, label=label)
ax_top.set_ylabel("Net Sales ($)")
ax_top.set_title("ML Model Forecasts vs Actual — Nov–Dec 2025", fontsize=12, fontweight="bold")
ax_top.legend(loc="upper left", fontsize=8, framealpha=0.9)
ax_top.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
ax_top.tick_params(axis="x", rotation=30)
ax_top.grid(True, alpha=0.3, linestyle="--", color="gray")

# Bottom-left: feature importance
ax_imp = fig.add_axes([0.06, 0.06, 0.25, 0.40])
imp_sorted = importances.sort_values(ascending=True)
ax_imp.barh(range(len(imp_sorted)), imp_sorted.values, color="gray", edgecolor="black", linewidth=0.5)
ax_imp.set_yticks(range(len(imp_sorted)))
ax_imp.set_yticklabels(imp_sorted.index, fontsize=7)
ax_imp.set_xlabel("Importance")
ax_imp.set_title("RF Feature Importance", fontsize=10, fontweight="bold")
ax_imp.grid(True, alpha=0.3, linestyle="--", color="gray")

# Bottom: 3 scatter plots
scatter_positions = [
    [0.38, 0.06, 0.18, 0.40],
    [0.59, 0.06, 0.18, 0.40],
    [0.80, 0.06, 0.18, 0.40],
]

for (name, pred), pos in zip(ml_preds.items(), scatter_positions):
    ax = fig.add_axes(pos)
    ax.scatter(y_test, pred, color="gray", edgecolor="black", s=20, linewidth=0.4, alpha=0.8)
    lims = [min(y_test.min(), pred.min()) - 300, max(y_test.max(), pred.max()) + 300]
    ax.plot(lims, lims, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Actual ($)", fontsize=8)
    ax.set_ylabel("Predicted ($)", fontsize=8)
    ax.set_title(name, fontsize=9, fontweight="bold")
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=0.3, linestyle="--", color="gray")
    r2 = 1 - np.sum((y_test - pred) ** 2) / np.sum((y_test - y_test.mean()) ** 2)
    ax.text(0.05, 0.90, f"R² = {r2:.3f}", transform=ax.transAxes, fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray"))

fig.savefig("figures/fig5_ml_results.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print(f"\nSaved → figures/fig5_ml_results.png")

print(f"\n{'=' * 70}")
print("  ML MODEL EVALUATION COMPLETE")
print(f"{'=' * 70}\n")
