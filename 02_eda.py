"""
Phase 2 — Exploratory Data Analysis
Retail client (2025)
APPM/STAT 4720/5720 Forecasting Tutorial
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# ── Load data ─────────────────────────────────────────────────────────────────

sales = pd.read_csv("data/sales_sales_by_date.csv", parse_dates=["date"])
dept = pd.read_csv("data/sales_daily_by_dept.csv", parse_dates=["date"])
dept_summary = pd.read_csv("data/sales_dept_summary.csv")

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
    "xtick.direction": "out",
    "ytick.direction": "out",
})

DOW_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_ORDER = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November", "December"]

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Daily Sales Time Series & Day-of-Week Averages
# ══════════════════════════════════════════════════════════════════════════════

fig1, (ax1a, ax1b) = plt.subplots(2, 1, figsize=(10, 7), gridspec_kw={"height_ratios": [2, 1]})

# Top panel: daily time series + 7-day rolling mean
sales["rolling_7d"] = sales["net_sales"].rolling(7, center=True).mean()

ax1a.plot(sales["date"], sales["net_sales"], color="gray", linewidth=0.5, alpha=0.7, label="Daily net sales")
ax1a.plot(sales["date"], sales["rolling_7d"], color="black", linewidth=1.5, linestyle="--", label="7-day rolling mean")

# Annotate top 5 sales days
top5 = sales.nlargest(5, "net_sales")
for _, row in top5.iterrows():
    ax1a.annotate(
        row["date"].strftime("%b %d"),
        xy=(row["date"], row["net_sales"]),
        xytext=(0, 12), textcoords="offset points",
        fontsize=7.5, ha="center", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="black", lw=0.5),
    )

ax1a.set_ylabel("Net Sales ($)")
ax1a.set_title("Daily Net Sales — Retail client, 2025", fontsize=12, fontweight="bold")
ax1a.legend(loc="upper left", fontsize=8, framealpha=0.9)
ax1a.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

# Bottom panel: average net_sales by day of week
dow_avg = sales.groupby("day_of_week")["net_sales"].mean().reindex(DOW_ORDER)
bars = ax1b.bar(range(7), dow_avg.values, color="gray", edgecolor="black", linewidth=0.6)

for bar, val in zip(bars, dow_avg.values):
    ax1b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
              f"${val:,.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

ax1b.set_xticks(range(7))
ax1b.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
ax1b.set_ylabel("Avg Net Sales ($)")
ax1b.set_title("Average Net Sales by Day of Week", fontsize=11, fontweight="bold")
ax1b.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

fig1.tight_layout()
fig1.savefig("figures/fig1_daily_sales.png", dpi=200, bbox_inches="tight")
plt.close(fig1)
print("Saved → figures/fig1_daily_sales.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Monthly Seasonality & Day-of-Week Distribution
# ══════════════════════════════════════════════════════════════════════════════

fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(12, 5))

# Left: average net_sales by month
month_avg = sales.groupby("month_name")["net_sales"].mean().reindex(MONTH_ORDER)
bars2 = ax2a.bar(range(12), month_avg.values, color="gray", edgecolor="black", linewidth=0.6)

for bar, val in zip(bars2, month_avg.values):
    ax2a.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
              f"${val:,.0f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", rotation=45)

ax2a.set_xticks(range(12))
ax2a.set_xticklabels([m[:3] for m in MONTH_ORDER], rotation=45, ha="right")
ax2a.set_ylabel("Avg Net Sales ($)")
ax2a.set_title("Average Net Sales by Month", fontsize=11, fontweight="bold")
ax2a.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

# Right: boxplot by day of week
sales["day_of_week"] = pd.Categorical(sales["day_of_week"], categories=DOW_ORDER, ordered=True)
sns.boxplot(
    data=sales, x="day_of_week", y="net_sales", ax=ax2b,
    color="lightgray", flierprops=dict(marker="o", markersize=3, markerfacecolor="black"),
    medianprops=dict(color="black", linewidth=1.5),
    boxprops=dict(edgecolor="black"),
    whiskerprops=dict(color="black"),
    capprops=dict(color="black"),
)
ax2b.set_xticklabels(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
ax2b.set_xlabel("")
ax2b.set_ylabel("Net Sales ($)")
ax2b.set_title("Net Sales Distribution by Day of Week", fontsize=11, fontweight="bold")
ax2b.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

fig2.tight_layout()
fig2.savefig("figures/fig2_seasonality.png", dpi=200, bbox_inches="tight")
plt.close(fig2)
print("Saved → figures/fig2_seasonality.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Department Breakdown
# ══════════════════════════════════════════════════════════════════════════════

fig3, (ax3a, ax3b) = plt.subplots(2, 1, figsize=(10, 8), gridspec_kw={"height_ratios": [1, 1]})

# Top: stacked area chart of daily department revenue
dept_cols = ["est_beer", "est_liquor", "est_cigarettes", "est_wine", "est_beverage", "est_other"]
dept_labels = ["Beer", "Liquor", "Cigarettes", "Wine", "Beverage", "Other"]
grays = ["#2d2d2d", "#555555", "#808080", "#a0a0a0", "#c0c0c0", "#e0e0e0"]

ax3a.stackplot(
    dept["date"],
    [dept[c] for c in dept_cols],
    labels=dept_labels,
    colors=grays,
    linewidth=0.3,
    edgecolor="white",
)
ax3a.set_ylabel("Daily Revenue ($)")
ax3a.set_title("Estimated Daily Revenue by Department", fontsize=11, fontweight="bold")
ax3a.legend(loc="upper left", fontsize=7.5, ncol=3, framealpha=0.9)
ax3a.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

# Bottom: horizontal bar — annual revenue + profit margin %
ds = dept_summary.sort_values("revenue", ascending=True)
y_pos = range(len(ds))

bars3 = ax3b.barh(y_pos, ds["revenue"].values, color="gray", edgecolor="black", linewidth=0.5)

for i, (_, row) in enumerate(ds.iterrows()):
    label = f"  ${row['revenue']:,.0f}  ({row['profit_pct']:.1f}% margin)"
    ax3b.text(row["revenue"] + 2000, i, label, va="center", fontsize=7, fontweight="bold")

ax3b.set_yticks(y_pos)
ax3b.set_yticklabels(ds["department"].values, fontsize=8)
ax3b.set_xlabel("Annual Revenue ($)")
ax3b.set_title("Annual Revenue & Profit Margin by Department", fontsize=11, fontweight="bold")
ax3b.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
ax3b.set_xlim(0, ds["revenue"].max() * 1.45)

fig3.tight_layout()
fig3.savefig("figures/fig3_dept_breakdown.png", dpi=200, bbox_inches="tight")
plt.close(fig3)
print("Saved → figures/fig3_dept_breakdown.png")

# ══════════════════════════════════════════════════════════════════════════════
# KEY EDA FINDINGS
# ══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("  KEY EDA FINDINGS")
print("=" * 60)

# Day-of-week pattern
best_dow = dow_avg.idxmax()
worst_dow = dow_avg.idxmin()
print(f"\n  Day-of-week effect:")
print(f"    Best day:  {best_dow} (avg ${dow_avg.max():,.2f})")
print(f"    Worst day: {worst_dow} (avg ${dow_avg.min():,.2f})")
print(f"    Spread:    ${dow_avg.max() - dow_avg.min():,.2f} ({((dow_avg.max()/dow_avg.min())-1)*100:.1f}% difference)")

# Monthly pattern
best_month = month_avg.idxmax()
worst_month = month_avg.idxmin()
print(f"\n  Monthly seasonality:")
print(f"    Best month:  {best_month} (avg ${month_avg.max():,.2f})")
print(f"    Worst month: {worst_month} (avg ${month_avg.min():,.2f})")
print(f"    Spread:      ${month_avg.max() - month_avg.min():,.2f}")

# Weekend vs weekday
wkday = sales[sales["is_weekend"] == 0]["net_sales"].mean()
wkend = sales[sales["is_weekend"] == 1]["net_sales"].mean()
print(f"\n  Weekend vs weekday:")
print(f"    Weekday avg: ${wkday:,.2f}")
print(f"    Weekend avg: ${wkend:,.2f}")
print(f"    Weekend premium: {((wkend/wkday)-1)*100:+.1f}%")

# Department dominance
top_dept = dept_summary.nlargest(2, "revenue")
print(f"\n  Department dominance:")
for _, row in top_dept.iterrows():
    print(f"    {row['department']:12s}  ${row['revenue']:>12,.2f}  ({row['revenue_share_pct']:.1f}% of revenue, {row['profit_pct']:.1f}% margin)")

# Highest margin departments
high_margin = dept_summary.nlargest(3, "profit_pct")
print(f"\n  Highest-margin departments:")
for _, row in high_margin.iterrows():
    print(f"    {row['department']:12s}  {row['profit_pct']:.1f}% margin  (${row['profit']:,.2f} profit)")

# Top 5 sales days
print(f"\n  Top 5 sales days:")
for _, row in top5.iterrows():
    print(f"    {row['date'].strftime('%Y-%m-%d')} ({row['day_of_week']:9s})  ${row['net_sales']:,.2f}")

print(f"\n{'=' * 60}\n")
