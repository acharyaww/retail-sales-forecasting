# Retail Sales Forecasting

Time-series forecasting pipeline for daily retail sales (365 days, by-department breakdown). Compares classical baselines, single ML models, and a global-pooled ensemble approach inspired by Montero-Manso & Hyndman (2021).

> **Data note:** Built on real point-of-sale data from a small retail client. The data files are kept private at the client's request — this repository is **code-only**. The pipeline expects CSVs in `data/` matching the schema documented below; bring your own and the scripts run end-to-end.

## Result

| Approach | Notes |
|---|---|
| Naive baseline (yesterday = today) | Reference point |
| Seasonal-naive (same weekday last week) | Captures weekly pattern |
| ARIMA / ETS | Classical statistical baselines |
| Random Forest, Gradient Boosting | Single ML models with engineered features |
| **Global-pooled ensemble** | **~24% improvement over the seasonal-naive baseline (RMSE)** |

## Pipeline

Run sequentially. Each script reads the previous stage's outputs and writes its own.

| # | Script | Purpose |
|--:|---|---|
| 01 | `01_data_validation.py` | Schema check, missing/duplicate audit, summary stats |
| 02 | `02_eda.py` | Trend, seasonality, day-of-week, department breakdown |
| 03 | `03_features.py` | Lags, rolling windows, calendar features |
| 04 | `04_baselines.py` | Naive, seasonal-naive, ARIMA, ETS |
| 05 | `05_ml_models.py` | Random Forest, Gradient Boosting |
| 06 | `06_global_ensemble.py` | Global-pool training across departments |
| 07 | `07_build_report.py` | Compiles the HTML findings report |

`build_features_util.py` is a helper imported by `03_features.py` onward.
`forecasting_tutorial.py` is a single-file walk-through covering the same ground for teaching purposes.

## Expected data schema

Two CSV files in `data/`:

**`sales_by_date.csv`** — daily totals
```
date, gross_total, credit, cash, tax, net_sales, day_of_week, month, month_name, is_weekend
```

**`sales_daily_by_dept.csv`** — daily sales broken out by product department
```
date, dept_1, dept_2, ..., dept_N
```

(In the original project, departments were the retailer's actual product categories.)

## How to run

```bash
pip install pandas numpy matplotlib scikit-learn statsmodels
# Drop your CSVs in data/, then:
python 01_data_validation.py
python 02_eda.py
python 03_features.py
python 04_baselines.py
python 05_ml_models.py
python 06_global_ensemble.py
python 07_build_report.py  # generates findings_report.html
```

## Reference

Montero-Manso, P., & Hyndman, R. J. (2021). Principles and algorithms for forecasting groups of time series: Locality and globality. *International Journal of Forecasting*, 37(4), 1632–1653.

## Coursework context

University of Colorado Boulder — APPM-STAT 4720/5720 Forecasting (Spring 2025).
