"""
============================================================
Time-Series Forecasting of Retail Sales
Montero-Manso & Hyndman (2021) — Live Tutorial
APPM-STAT 4720 / 5720 | Manas Raman Acharya | CU Boulder
Data: Retail client, Jan-Dec 2025
============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 — DATA
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("SECTION 1: Data Loading")
print("=" * 60)

dates = [
    "01/01/2025","01/02/2025","01/03/2025","01/04/2025","01/05/2025",
    "01/06/2025","01/07/2025","01/08/2025","01/09/2025","01/10/2025",
    "01/11/2025","01/12/2025","01/13/2025","01/14/2025","01/15/2025",
    "01/16/2025","01/17/2025","01/18/2025","01/19/2025","01/20/2025",
    "01/21/2025","01/22/2025","01/23/2025","01/24/2025","01/25/2025",
    "01/26/2025","01/27/2025","01/28/2025","01/29/2025","01/30/2025",
    "01/31/2025","02/01/2025","02/02/2025","02/03/2025","02/04/2025",
    "02/05/2025","02/06/2025","02/07/2025","02/08/2025","02/09/2025",
    "02/10/2025","02/11/2025","02/12/2025","02/13/2025","02/14/2025",
    "02/15/2025","02/16/2025","02/17/2025","02/18/2025","02/19/2025",
    "02/20/2025","02/21/2025","02/22/2025","02/23/2025","02/24/2025",
    "02/25/2025","02/26/2025","02/27/2025","02/28/2025","03/01/2025",
    "03/02/2025","03/03/2025","03/04/2025","03/05/2025","03/06/2025",
    "03/07/2025","03/08/2025","03/09/2025","03/10/2025","03/11/2025",
    "03/12/2025","03/13/2025","03/14/2025","03/15/2025","03/16/2025",
    "03/17/2025","03/18/2025","03/19/2025","03/20/2025","03/21/2025",
    "03/22/2025","03/23/2025","03/24/2025","03/25/2025","03/26/2025",
    "03/27/2025","03/28/2025","03/29/2025","03/30/2025","03/31/2025",
    "04/01/2025","04/02/2025","04/03/2025","04/04/2025","04/05/2025",
    "04/06/2025","04/07/2025","04/08/2025","04/09/2025","04/10/2025",
    "04/11/2025","04/12/2025","04/13/2025","04/14/2025","04/15/2025",
    "04/16/2025","04/17/2025","04/18/2025","04/19/2025","04/20/2025",
    "04/21/2025","04/22/2025","04/23/2025","04/24/2025","04/25/2025",
    "04/26/2025","04/27/2025","04/28/2025","04/29/2025","04/30/2025",
    "05/01/2025","05/02/2025","05/03/2025","05/04/2025","05/05/2025",
    "05/06/2025","05/07/2025","05/08/2025","05/09/2025","05/10/2025",
    "05/11/2025","05/12/2025","05/13/2025","05/14/2025","05/15/2025",
    "05/16/2025","05/17/2025","05/18/2025","05/19/2025","05/20/2025",
    "05/21/2025","05/22/2025","05/23/2025","05/24/2025","05/25/2025",
    "05/26/2025","05/27/2025","05/28/2025","05/29/2025","05/30/2025",
    "05/31/2025","06/01/2025","06/02/2025","06/03/2025","06/04/2025",
    "06/05/2025","06/06/2025","06/07/2025","06/08/2025","06/09/2025",
    "06/10/2025","06/11/2025","06/12/2025","06/13/2025","06/14/2025",
    "06/15/2025","06/16/2025","06/17/2025","06/18/2025","06/19/2025",
    "06/20/2025","06/21/2025","06/22/2025","06/23/2025","06/24/2025",
    "06/25/2025","06/26/2025","06/27/2025","06/28/2025","06/29/2025",
    "06/30/2025","07/01/2025","07/02/2025","07/03/2025","07/04/2025",
    "07/05/2025","07/06/2025","07/07/2025","07/08/2025","07/09/2025",
    "07/10/2025","07/11/2025","07/12/2025","07/13/2025","07/14/2025",
    "07/15/2025","07/16/2025","07/17/2025","07/18/2025","07/19/2025",
    "07/20/2025","07/21/2025","07/22/2025","07/23/2025","07/24/2025",
    "07/25/2025","07/26/2025","07/27/2025","07/28/2025","07/29/2025",
    "07/30/2025","07/31/2025","08/01/2025","08/02/2025","08/03/2025",
    "08/04/2025","08/05/2025","08/06/2025","08/07/2025","08/08/2025",
    "08/09/2025","08/10/2025","08/11/2025","08/12/2025","08/13/2025",
    "08/14/2025","08/15/2025","08/16/2025","08/17/2025","08/18/2025",
    "08/19/2025","08/20/2025","08/21/2025","08/22/2025","08/23/2025",
    "08/24/2025","08/25/2025","08/26/2025","08/27/2025","08/28/2025",
    "08/29/2025","08/30/2025","08/31/2025","09/01/2025","09/02/2025",
    "09/03/2025","09/04/2025","09/05/2025","09/06/2025","09/07/2025",
    "09/08/2025","09/09/2025","09/10/2025","09/11/2025","09/12/2025",
    "09/13/2025","09/14/2025","09/15/2025","09/16/2025","09/17/2025",
    "09/18/2025","09/19/2025","09/20/2025","09/21/2025","09/22/2025",
    "09/23/2025","09/24/2025","09/25/2025","09/26/2025","09/27/2025",
    "09/28/2025","09/29/2025","09/30/2025","10/01/2025","10/02/2025",
    "10/03/2025","10/04/2025","10/05/2025","10/06/2025","10/07/2025",
    "10/08/2025","10/09/2025","10/10/2025","10/11/2025","10/12/2025",
    "10/13/2025","10/14/2025","10/15/2025","10/16/2025","10/17/2025",
    "10/18/2025","10/19/2025","10/20/2025","10/21/2025","10/22/2025",
    "10/23/2025","10/24/2025","10/25/2025","10/26/2025","10/27/2025",
    "10/28/2025","10/29/2025","10/30/2025","10/31/2025","11/01/2025",
    "11/02/2025","11/03/2025","11/04/2025","11/05/2025","11/06/2025",
    "11/07/2025","11/08/2025","11/09/2025","11/10/2025","11/11/2025",
    "11/12/2025","11/13/2025","11/14/2025","11/15/2025","11/16/2025",
    "11/17/2025","11/18/2025","11/19/2025","11/20/2025","11/21/2025",
    "11/22/2025","11/23/2025","11/24/2025","11/25/2025","11/26/2025",
    "11/27/2025","11/28/2025","11/29/2025","11/30/2025","12/01/2025",
    "12/02/2025","12/03/2025","12/04/2025","12/05/2025","12/06/2025",
    "12/07/2025","12/08/2025","12/09/2025","12/10/2025","12/11/2025",
    "12/12/2025","12/13/2025","12/14/2025","12/15/2025","12/16/2025",
    "12/17/2025","12/18/2025","12/19/2025","12/20/2025","12/21/2025",
    "12/22/2025","12/23/2025","12/24/2025","12/25/2025","12/26/2025",
    "12/27/2025","12/28/2025","12/29/2025","12/30/2025","12/31/2025",
]

net_sales = [
    2099.47,2546.55,3288.51,2719.28,3059.73,2947.86,2382.74,3002.63,3013.55,
    3722.55,4059.00,2758.23,2144.86,2514.46,2695.01,2964.84,3858.83,3080.45,
    2563.18,1932.35,2744.05,2661.71,2574.22,3769.99,3262.94,2511.56,2367.89,
    2581.65,2744.46,3309.93,4408.20,4602.82,2922.57,2840.47,3123.48,3059.47,
    3090.53,4499.78,4330.60,3565.77,2226.15,2682.45,2763.47,3061.33,4565.78,
    2993.78,2537.46,2765.13,2103.43,3039.76,3034.93,3625.96,4307.68,3680.04,
    3424.11,4219.79,3017.40,3434.85,4301.72,3915.72,3411.00,3164.02,2862.13,
    3120.30,3250.35,3791.63,5059.91,3775.10,3075.53,3311.70,2968.89,3189.47,
    4369.93,4848.67,3192.21,3224.75,3111.87,2631.68,3319.81,4789.92,3890.73,
    2962.24,2641.77,3356.90,3282.74,3400.75,4716.64,3433.21,3158.71,2862.91,
    2983.52,3435.02,3262.04,3614.37,4141.40,2851.80,2754.35,3070.53,3428.31,
    3879.22,4763.55,5120.32,2977.82,3047.07,3197.21,3006.18,3113.57,3845.25,
    4237.29,2944.19,2840.55,3241.09,3207.50,3053.68,3758.53,4158.93,3299.99,
    3188.93,2741.65,3633.49,3595.60,4801.96,5271.29,3255.61,2735.93,2740.69,
    3251.29,3558.20,5457.96,4460.37,3537.16,2990.35,3296.74,2945.66,3027.90,
    4881.56,4044.25,3326.85,2791.33,2658.73,3306.55,3851.29,4279.91,4566.91,
    2890.79,2859.85,2905.76,3327.48,3568.74,4971.02,4234.18,3091.23,2847.52,
    2767.23,3144.79,3118.63,4849.17,5210.50,3208.29,3172.94,3071.34,3056.65,
    3147.57,4540.05,5488.19,3939.93,2687.68,3191.62,3798.98,3099.01,4338.16,
    4936.41,3603.72,2685.33,2975.16,3247.72,3718.26,4667.44,5033.46,3073.11,
    2789.96,3121.14,3583.24,5863.02,6812.18,4118.55,3008.65,2719.51,3386.49,
    3440.16,3477.19,4457.19,4650.64,3175.07,3229.13,3149.32,2929.32,2977.78,
    4451.48,3728.14,3015.81,3302.75,2575.42,3264.86,3354.94,5183.06,4854.54,
    3656.80,2647.36,3331.71,3278.19,3768.46,4655.67,4416.88,2990.37,2819.29,
    2875.59,3408.47,3224.89,4622.65,4785.68,2820.43,2873.21,3429.42,3283.44,
    2910.00,5521.61,4814.77,2960.26,3358.04,2815.90,2910.92,3330.97,4307.94,
    4099.51,3022.53,3154.19,2563.91,3069.18,3921.62,4386.78,4563.47,3832.62,
    2755.64,2937.15,2941.29,2765.75,4804.27,4837.57,3529.33,2421.70,3154.53,
    3063.83,3481.81,4758.21,4662.78,2717.44,3142.21,2745.48,2492.14,3161.85,
    4488.84,4497.98,3061.67,2824.86,2819.22,3188.14,3295.25,4515.65,4340.73,
    3290.65,3134.21,3025.70,3357.96,3907.19,4344.71,4195.41,2958.57,2909.48,
    2896.65,2961.24,3391.90,4081.30,3541.72,2943.44,2493.23,2631.85,3201.28,
    3142.65,4198.84,3737.48,2759.98,2396.36,2652.49,2776.76,3003.46,4164.02,
    4112.85,2815.21,2680.40,2902.91,3200.79,3268.24,5485.82,3826.47,3315.82,
    2380.92,2830.03,3043.38,3183.78,4488.95,4708.39,2677.75,2855.89,2399.02,
    2823.35,3179.44,4543.84,3825.24,3153.77,2659.46,2872.75,2910.33,2879.28,
    3810.31,3927.15,2805.98,3340.72,3337.29,5148.83,5282.66,3047.77,3523.92,
    2569.46,2400.95,2756.08,2335.54,2808.06,4384.12,3972.31,2678.93,2536.49,
    3083.67,2938.14,3129.89,4088.46,4166.12,2896.24,2819.92,2971.91,3188.81,
    3402.73,5336.68,4751.73,2883.38,3550.35,3653.52,6888.15,4424.31,3502.75,
    3890.00,2218.57,2811.36,3834.20,7949.01,
]

df = pd.DataFrame({'net': net_sales}, index=pd.to_datetime(dates, format='%m/%d/%Y'))
df.index.name = 'date'

print(f"\nLoaded {len(df)} days of sales data")
print(f"Date range: {df.index[0].date()} to {df.index[-1].date()}")
print(f"\nSummary statistics:")
print(df['net'].describe().round(2).to_string())

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 — EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SECTION 2: Exploratory Data Analysis")
print("=" * 60)

fig, axes = plt.subplots(3, 1, figsize=(13, 10))
fig.suptitle("Retail client — 2025 Sales Analysis", fontsize=13, y=0.98)

# Daily series
axes[0].plot(df.index, df['net'], color='#222', linewidth=0.7, alpha=0.9)
axes[0].set_ylabel("Net Sales ($)")
axes[0].set_title("Daily Net Sales", fontsize=11)
axes[0].xaxis.set_major_formatter(mdates.DateFormatter('%b'))
axes[0].xaxis.set_major_locator(mdates.MonthLocator())

# Annotate holiday peaks
peaks = {
    '07/04': (pd.Timestamp('2025-07-04'), 6812.18),
    '12/24': (pd.Timestamp('2025-12-24'), 6888.15),
    '12/31': (pd.Timestamp('2025-12-31'), 7949.01),
}
for label, (dt, val) in peaks.items():
    axes[0].annotate(label, xy=(dt, val), xytext=(0, 8),
                     textcoords='offset points', fontsize=8,
                     ha='center', color='#555')

# 7-day rolling mean overlay
roll7 = df['net'].rolling(7, center=True).mean()
axes[0].plot(df.index, roll7, color='#888', linewidth=1.5,
             linestyle='--', label='7-day rolling mean')
axes[0].legend(fontsize=9)

# Day-of-week bar
df['dow'] = df.index.dayofweek
dow_avg = df.groupby('dow')['net'].mean()
day_labels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
bars = axes[1].bar(day_labels, dow_avg.values, color='#333', edgecolor='white', linewidth=0.5)
axes[1].set_ylabel("Mean Net Sales ($)")
axes[1].set_title("Average Sales by Day of Week", fontsize=11)
axes[1].axhline(dow_avg.mean(), color='#999', linestyle='--', linewidth=1, label='overall mean')
axes[1].legend(fontsize=9)
for bar, val in zip(bars, dow_avg.values):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                 f'${val:,.0f}', ha='center', va='bottom', fontsize=8)

# Monthly bar
df['month'] = df.index.month
month_avg = df.groupby('month')['net'].mean()
month_labels = ['Jan','Feb','Mar','Apr','May','Jun',
                'Jul','Aug','Sep','Oct','Nov','Dec']
axes[2].bar(month_labels, month_avg.values, color='#333', edgecolor='white', linewidth=0.5)
axes[2].set_ylabel("Mean Net Sales ($)")
axes[2].set_title("Average Sales by Month", fontsize=11)
axes[2].axhline(month_avg.mean(), color='#999', linestyle='--', linewidth=1)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/fig1_eda.png', dpi=150, bbox_inches='tight')
plt.show()
print("-> Figure 1 saved: fig1_eda.png")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 — FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SECTION 3: Feature Engineering")
print("=" * 60)

def build_features(df):
    d = df.copy()

    # Lag features
    d['lag_1']  = d['net'].shift(1)
    d['lag_2']  = d['net'].shift(2)
    d['lag_7']  = d['net'].shift(7)
    d['lag_14'] = d['net'].shift(14)

    # Rolling statistics (shift by 1 to avoid data leakage)
    d['roll_7']     = d['net'].shift(1).rolling(7).mean()
    d['roll_30']    = d['net'].shift(1).rolling(30).mean()
    d['roll_7_std'] = d['net'].shift(1).rolling(7).std()

    # Calendar features
    d['dow']        = d.index.dayofweek        # 0=Mon, 6=Sun
    d['month']      = d.index.month
    d['is_weekend'] = (d['dow'] >= 5).astype(int)

    # Holiday indicator (major drinking holidays in Colorado)
    holidays = pd.to_datetime([
        '2025-01-01',  # New Year's Day
        '2025-02-14',  # Valentine's Day
        '2025-03-17',  # St. Patrick's Day
        '2025-05-26',  # Memorial Day
        '2025-07-04',  # Independence Day
        '2025-09-01',  # Labor Day
        '2025-10-31',  # Halloween
        '2025-11-27',  # Thanksgiving
        '2025-12-24',  # Christmas Eve
        '2025-12-25',  # Christmas
        '2025-12-31',  # New Year's Eve
    ])
    d['is_holiday'] = d.index.isin(holidays).astype(int)

    return d.dropna()

df_feat = build_features(df)

FEATURES = ['lag_1', 'lag_2', 'lag_7', 'lag_14',
            'roll_7', 'roll_30', 'roll_7_std',
            'dow', 'month', 'is_weekend', 'is_holiday']
TARGET = 'net'

print(f"\nFeature matrix: {df_feat[FEATURES].shape[0]} rows x {len(FEATURES)} features")
print(f"\nFeature preview:")
print(df_feat[FEATURES].head(4).round(2).to_string())

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 — TRAIN / TEST SPLIT + BASELINES
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SECTION 4: Baseline Models")
print("=" * 60)

cutoff = '2025-11-01'
train = df_feat[df_feat.index <  cutoff]
test  = df_feat[df_feat.index >= cutoff]

X_train, y_train = train[FEATURES], train[TARGET]
X_test,  y_test  = test[FEATURES],  test[TARGET]

print(f"\nTrain: {len(train)} days ({train.index[0].date()} to {train.index[-1].date()})")
print(f"Test:  {len(test)} days  ({test.index[0].date()}  to {test.index[-1].date()})")

# Helper metrics
def smape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return 200 * np.mean(np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred)))

def report(name, y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    sp   = smape(y_true, y_pred)
    print(f"  {name:<25}  MAE=${mae:>6,.0f}  RMSE=${rmse:>6,.0f}  sMAPE={sp:>5.1f}%")
    return {'model': name, 'mae': mae, 'rmse': rmse, 'smape': sp, 'preds': np.array(y_pred)}

results = {}

# Naive
naive_preds = test['lag_1'].values
results['Naive'] = report("Naive", y_test, naive_preds)

# Seasonal naive (same day last week)
snaive_preds = test['lag_7'].values
results['Seasonal Naive'] = report("Seasonal Naive", y_test, snaive_preds)

# ARIMA(7,1,1)
print("\n  Fitting ARIMA(7,1,1)...")
train_series = df[df.index < cutoff]['net']
arima_model  = ARIMA(train_series, order=(7, 1, 1)).fit()
arima_preds  = arima_model.forecast(steps=len(test)).values
results['ARIMA(7,1,1)'] = report("ARIMA(7,1,1)", y_test, arima_preds)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 — ML MODELS
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SECTION 5: Machine Learning Models")
print("=" * 60)

# Random Forest
print("\n  Fitting Random Forest...")
rf = RandomForestRegressor(
    n_estimators     = 500,
    max_depth        = 6,
    min_samples_leaf = 5,
    random_state     = 42,
    n_jobs           = -1
)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)
results['Random Forest'] = report("Random Forest", y_test, rf_preds)

# Feature importance
importances = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\n  Random Forest feature importances:")
for feat, imp in importances.items():
    bar = '█' * int(imp * 40)
    print(f"    {feat:<15} {bar:<40} {imp:.3f}")

# Gradient Boosting
print("\n  Fitting Gradient Boosting...")
gb = GradientBoostingRegressor(
    n_estimators  = 400,
    learning_rate = 0.04,
    max_depth     = 4,
    subsample     = 0.8,
    random_state  = 42
)
gb.fit(X_train, y_train)
gb_preds = gb.predict(X_test)
results['Gradient Boosting'] = report("Gradient Boosting", y_test, gb_preds)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 — ENSEMBLING
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SECTION 6: Ensemble (ARIMA + Gradient Boosting)")
print("=" * 60)

ens_preds = 0.5 * arima_preds + 0.5 * gb_preds
results['Ensemble'] = report("Ensemble (ARIMA+GBM)", y_test, ens_preds)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 — SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SECTION 7: Final Comparison")
print("=" * 60)

arima_mae = results['ARIMA(7,1,1)']['mae']
print(f"\n{'Model':<28} {'MAE':>8} {'RMSE':>8} {'sMAPE':>8} {'vs ARIMA':>10}")
print("-" * 66)
for name, r in results.items():
    diff = f"{((r['mae'] - arima_mae) / arima_mae * 100):+.0f}%" if name != 'ARIMA(7,1,1)' else "baseline"
    print(f"  {name:<26} ${r['mae']:>6,.0f}  ${r['rmse']:>6,.0f}  {r['smape']:>6.1f}%  {diff:>10}")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 8 — FORECAST PLOT
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("SECTION 8: Forecast Visualisation")
print("=" * 60)

fig, axes = plt.subplots(2, 1, figsize=(13, 9))
fig.suptitle("Nov–Dec 2025: Actual vs Forecasts", fontsize=13)

# Full forecast comparison
ax = axes[0]
ax.plot(y_test.index, y_test.values,   label='Actual',          color='#111', linewidth=2)
ax.plot(y_test.index, arima_preds,     label='ARIMA(7,1,1)',    color='#999', linewidth=1.2, linestyle='--')
ax.plot(y_test.index, rf_preds,        label='Random Forest',   color='#666', linewidth=1.2, linestyle='-.')
ax.plot(y_test.index, gb_preds,        label='Gradient Boosting', color='#444', linewidth=1.2, linestyle=':')
ax.plot(y_test.index, ens_preds,       label='Ensemble',        color='#111', linewidth=2, linestyle='-', alpha=0.5)
ax.legend(fontsize=9, loc='upper left')
ax.set_ylabel("Net Sales ($)")
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
plt.setp(ax.get_xticklabels(), rotation=30, ha='right', fontsize=8)

# Residuals
ax2 = axes[1]
ax2.bar(y_test.index, y_test.values - ens_preds,
        color=np.where(y_test.values - ens_preds >= 0, '#333', '#aaa'),
        width=0.8, label='Ensemble residuals')
ax2.axhline(0, color='#111', linewidth=1)
ax2.set_ylabel("Residual ($)")
ax2.set_title("Ensemble Residuals (Actual − Predicted)", fontsize=11)
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
ax2.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
plt.setp(ax2.get_xticklabels(), rotation=30, ha='right', fontsize=8)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/fig2_forecasts.png', dpi=150, bbox_inches='tight')
plt.show()
print("-> Figure 2 saved: fig2_forecasts.png")

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
print("""
EXERCISES FOR THE CLASS:
  1. Add lag_30 — does it help?
  2. Change ARIMA(7,1,1) to ARIMA(1,1,1) — how much does sMAPE increase?
  3. Remove all calendar features — quantify their contribution.
  4. Find optimal ensemble weights w* that minimise MAE on test set.
     Is this a fair evaluation? What would you do differently?
  5. We have one series. How would you build a GLOBAL model?
     Hint: what other series are already implicit in this dataset?
""")
