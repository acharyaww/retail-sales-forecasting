"""
Phase 1 — Data Loading & Validation
Retail client (2025)
APPM/STAT 4720/5720 Forecasting Tutorial
"""

import pandas as pd
import numpy as np
from io import StringIO

# ── 1. Load datasets ─────────────────────────────────────────────────────────

sales = pd.read_csv("data/sales_sales_by_date.csv", parse_dates=["date"])
dept = pd.read_csv("data/sales_daily_by_dept.csv", parse_dates=["date"])

print("=" * 70)
print("  RETAIL CLIENT — DATA VALIDATION REPORT")
print("=" * 70)

# ── 2. Basic shape & info ────────────────────────────────────────────────────

print(f"\n{'─' * 70}")
print("1. DATASET OVERVIEW")
print(f"{'─' * 70}")
print(f"  sales_by_date:    {sales.shape[0]} rows × {sales.shape[1]} columns")
print(f"  daily_by_dept:    {dept.shape[0]} rows × {dept.shape[1]} columns")
print(f"  Date range:       {sales['date'].min().date()} to {sales['date'].max().date()}")
print(f"  Number of days:   {sales.shape[0]}")

# ── 3. Missing values ────────────────────────────────────────────────────────

print(f"\n{'─' * 70}")
print("2. MISSING VALUES")
print(f"{'─' * 70}")

sales_missing = sales.isnull().sum()
dept_missing = dept.isnull().sum()

if sales_missing.sum() == 0 and dept_missing.sum() == 0:
    print("  ✓ No missing values in either dataset.")
else:
    print("  sales_by_date missing:")
    print(sales_missing[sales_missing > 0].to_string(header=False))
    print("  daily_by_dept missing:")
    print(dept_missing[dept_missing > 0].to_string(header=False))

# ── 4. Duplicate dates ───────────────────────────────────────────────────────

print(f"\n{'─' * 70}")
print("3. DUPLICATE DATES")
print(f"{'─' * 70}")

sales_dupes = sales["date"].duplicated().sum()
dept_dupes = dept["date"].duplicated().sum()

if sales_dupes == 0 and dept_dupes == 0:
    print("  ✓ No duplicate dates in either dataset.")
else:
    print(f"  sales_by_date duplicates: {sales_dupes}")
    print(f"  daily_by_dept duplicates: {dept_dupes}")

# ── 5. Summary statistics ────────────────────────────────────────────────────

print(f"\n{'─' * 70}")
print("4. SUMMARY STATISTICS")
print(f"{'─' * 70}")

# Net sales from the sales file
summary_cols_sales = ["net_sales"]
summary_cols_dept = ["est_beer", "est_liquor", "est_cigarettes", "est_wine", "est_beverage", "est_other"]

all_summary = pd.DataFrame()

for col in summary_cols_sales:
    all_summary[col] = sales[col].describe()[["mean", "std", "min", "max"]]

for col in summary_cols_dept:
    all_summary[col] = dept[col].describe()[["mean", "std", "min", "max"]]

all_summary.index = ["mean", "std", "min", "max"]
print(f"\n  n_days = {sales.shape[0]}")
print(f"  date_range = {sales['date'].min().date()} to {sales['date'].max().date()}\n")
print(all_summary.round(2).to_string())

# ── 6. Outlier detection (3σ rule) ───────────────────────────────────────────

print(f"\n{'─' * 70}")
print("5. OUTLIER DETECTION (net_sales > 3σ from mean)")
print(f"{'─' * 70}")

mean_ns = sales["net_sales"].mean()
std_ns = sales["net_sales"].std()
lower = mean_ns - 3 * std_ns
upper = mean_ns + 3 * std_ns

outliers = sales[(sales["net_sales"] < lower) | (sales["net_sales"] > upper)][["date", "net_sales"]].copy()
outliers["date"] = outliers["date"].dt.date
outliers["z_score"] = ((outliers["net_sales"] - mean_ns) / std_ns).round(2)

if outliers.empty:
    print("  ✓ No days exceed 3 standard deviations from the mean.")
else:
    print(f"  Mean: ${mean_ns:,.2f}  |  Std: ${std_ns:,.2f}")
    print(f"  3σ bounds: [${lower:,.2f}, ${upper:,.2f}]\n")
    print(f"  {len(outliers)} outlier day(s) found:\n")
    for _, row in outliers.iterrows():
        print(f"    {row['date']}   net_sales = ${row['net_sales']:,.2f}   (z = {row['z_score']:+.2f})")

# ── 7. Annual gross total verification ───────────────────────────────────────

print(f"\n{'─' * 70}")
print("6. ANNUAL GROSS TOTAL VERIFICATION")
print(f"{'─' * 70}")

expected_gross = 1_354_857.16
actual_gross = sales["gross_total"].sum()
diff = abs(actual_gross - expected_gross)

print(f"  Expected: ${expected_gross:,.2f}")
print(f"  Actual:   ${actual_gross:,.2f}")
print(f"  Diff:     ${diff:,.2f}")

if diff < 0.02:
    print("  ✓ Annual gross total MATCHES expected value.")
else:
    print(f"  ✗ MISMATCH — difference of ${diff:,.2f}")

# ── 8. Cross-dataset consistency ─────────────────────────────────────────────

print(f"\n{'─' * 70}")
print("7. CROSS-DATASET CONSISTENCY")
print(f"{'─' * 70}")

merged = sales.merge(dept, on="date", suffixes=("_sales", "_dept"))
gross_match = np.allclose(merged["gross_total_sales"], merged["gross_total_dept"], atol=0.01)
net_match = np.allclose(merged["net_sales_sales"], merged["net_sales_dept"], atol=0.01)

print(f"  Dates in both files:    {len(merged)} / {len(sales)}")
print(f"  gross_total consistent: {'✓ Yes' if gross_match else '✗ No'}")
print(f"  net_sales consistent:   {'✓ Yes' if net_match else '✗ No'}")

# Department estimates should sum close to net_sales
dept_sum = dept[summary_cols_dept].sum(axis=1)
dept_vs_net = np.allclose(dept_sum, dept["net_sales"], atol=0.02)
print(f"  Dept estimates sum to net_sales: {'✓ Yes' if dept_vs_net else '✗ No (checking tolerance...)'}")

if not dept_vs_net:
    max_diff = (dept_sum - dept["net_sales"]).abs().max()
    print(f"    Max row-level difference: ${max_diff:,.2f}")

print(f"\n{'=' * 70}")
print("  VALIDATION COMPLETE")
print(f"{'=' * 70}\n")

# ── 9. Save validation report to file ────────────────────────────────────────

# Capture everything we printed by re-building the report as a string
report_lines = []
report_lines.append("=" * 70)
report_lines.append("  RETAIL CLIENT — DATA VALIDATION REPORT")
report_lines.append("=" * 70)

report_lines.append(f"\n{'─' * 70}")
report_lines.append("1. DATASET OVERVIEW")
report_lines.append(f"{'─' * 70}")
report_lines.append(f"  sales_by_date:    {sales.shape[0]} rows × {sales.shape[1]} columns")
report_lines.append(f"  daily_by_dept:    {dept.shape[0]} rows × {dept.shape[1]} columns")
report_lines.append(f"  Date range:       {sales['date'].min().date()} to {sales['date'].max().date()}")
report_lines.append(f"  Number of days:   {sales.shape[0]}")

report_lines.append(f"\n{'─' * 70}")
report_lines.append("2. MISSING VALUES")
report_lines.append(f"{'─' * 70}")
if sales_missing.sum() == 0 and dept_missing.sum() == 0:
    report_lines.append("  No missing values in either dataset.")
else:
    report_lines.append(f"  sales_by_date: {sales_missing[sales_missing > 0].to_dict()}")
    report_lines.append(f"  daily_by_dept: {dept_missing[dept_missing > 0].to_dict()}")

report_lines.append(f"\n{'─' * 70}")
report_lines.append("3. DUPLICATE DATES")
report_lines.append(f"{'─' * 70}")
if sales_dupes == 0 and dept_dupes == 0:
    report_lines.append("  No duplicate dates in either dataset.")

report_lines.append(f"\n{'─' * 70}")
report_lines.append("4. SUMMARY STATISTICS")
report_lines.append(f"{'─' * 70}")
report_lines.append(f"  n_days = {sales.shape[0]}")
report_lines.append(f"  date_range = {sales['date'].min().date()} to {sales['date'].max().date()}\n")
report_lines.append(all_summary.round(2).to_string())

report_lines.append(f"\n{'─' * 70}")
report_lines.append("5. OUTLIER DETECTION (net_sales > 3 std dev from mean)")
report_lines.append(f"{'─' * 70}")
report_lines.append(f"  Mean: ${mean_ns:,.2f}  |  Std: ${std_ns:,.2f}")
report_lines.append(f"  3-sigma bounds: [${lower:,.2f}, ${upper:,.2f}]")
if outliers.empty:
    report_lines.append("  No days exceed 3 standard deviations from the mean.")
else:
    report_lines.append(f"  {len(outliers)} outlier day(s) found:")
    for _, row in outliers.iterrows():
        report_lines.append(f"    {row['date']}   net_sales = ${row['net_sales']:,.2f}   (z = {row['z_score']:+.2f})")

report_lines.append(f"\n{'─' * 70}")
report_lines.append("6. ANNUAL GROSS TOTAL VERIFICATION")
report_lines.append(f"{'─' * 70}")
report_lines.append(f"  Expected: ${expected_gross:,.2f}")
report_lines.append(f"  Actual:   ${actual_gross:,.2f}")
report_lines.append(f"  Diff:     ${diff:,.2f}")
if diff < 0.02:
    report_lines.append("  MATCH — annual gross total verified.")
else:
    report_lines.append(f"  MISMATCH — difference of ${diff:,.2f}")

report_lines.append(f"\n{'─' * 70}")
report_lines.append("7. CROSS-DATASET CONSISTENCY")
report_lines.append(f"{'─' * 70}")
report_lines.append(f"  Dates in both files:    {len(merged)} / {len(sales)}")
report_lines.append(f"  gross_total consistent: {'Yes' if gross_match else 'No'}")
report_lines.append(f"  net_sales consistent:   {'Yes' if net_match else 'No'}")
report_lines.append(f"  Dept estimates sum to net_sales: {'Yes' if dept_vs_net else 'No'}")
if not dept_vs_net:
    report_lines.append(f"    Max row-level difference: ${max_diff:,.2f}")

report_lines.append(f"\n{'=' * 70}")
report_lines.append("  VALIDATION COMPLETE")
report_lines.append(f"{'=' * 70}")

with open("validation_report.txt", "w") as f:
    f.write("\n".join(report_lines) + "\n")

print("Saved → validation_report.txt")
