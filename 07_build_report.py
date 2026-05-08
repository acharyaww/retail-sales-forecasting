"""
Phase 7 — Final Report & Tutorial Document
Retail client (2025)
APPM/STAT 4720/5720 Forecasting Tutorial

Generates a self-contained HTML tutorial with embedded figures and MathJax.
"""

import base64
import os
import pandas as pd
import numpy as np

# ── Load data for statistics ──────────────────────────────────────────────────

sales = pd.read_csv("data/sales_sales_by_date.csv", parse_dates=["date"])
dept = pd.read_csv("data/sales_daily_by_dept.csv", parse_dates=["date"])
dept_summary = pd.read_csv("data/sales_dept_summary.csv")


def embed_image(path):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f'<img src="data:image/png;base64,{b64}" style="width:100%; max-width:900px; margin:1.5em auto; display:block;">'


def stat_row(label, series):
    return (f"<tr><td>{label}</td>"
            f"<td>${series.mean():,.2f}</td>"
            f"<td>${series.std():,.2f}</td>"
            f"<td>${series.min():,.2f}</td>"
            f"<td>${series.max():,.2f}</td></tr>")


# ── Build statistics table rows ───────────────────────────────────────────────

stat_rows = ""
for label, col, source in [
    ("Net Sales", "net_sales", sales),
    ("Beer (est.)", "est_beer", dept),
    ("Liquor (est.)", "est_liquor", dept),
    ("Cigarettes (est.)", "est_cigarettes", dept),
    ("Wine (est.)", "est_wine", dept),
    ("Beverage (est.)", "est_beverage", dept),
    ("Other (est.)", "est_other", dept),
]:
    stat_rows += stat_row(label, source[col])

# ── Embed figures ─────────────────────────────────────────────────────────────

fig1 = embed_image("figures/fig1_daily_sales.png")
fig2 = embed_image("figures/fig2_seasonality.png")
fig3 = embed_image("figures/fig3_dept_breakdown.png")
fig4 = embed_image("figures/fig4_baseline_forecasts.png")
fig5 = embed_image("figures/fig5_ml_results.png")
fig6 = embed_image("figures/fig6_global_ensemble.png")

# ── Build HTML ────────────────────────────────────────────────────────────────

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Time-Series Forecasting of Retail Sales — Tutorial</title>
<link href="https://fonts.googleapis.com/css2?family=EB+Garamond:ital,wght@0,400;0,600;0,700;1,400&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<script>
  window.MathJax = {{
    tex: {{ inlineMath: [['$','$'], ['\\\\(','\\\\)']], displayMath: [['$$','$$'], ['\\\\[','\\\\]']] }},
    svg: {{ fontCache: 'global' }}
  }};
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js" async></script>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    font-family: 'EB Garamond', Georgia, serif;
    font-size: 18px;
    line-height: 1.7;
    color: #1a1a1a;
    background: #fff;
    max-width: 820px;
    margin: 0 auto;
    padding: 2em 1.5em 4em;
  }}
  h1 {{
    font-size: 2.2em;
    font-weight: 700;
    text-align: center;
    margin: 2em 0 0.3em;
    line-height: 1.2;
  }}
  h2 {{
    font-size: 1.5em;
    font-weight: 700;
    margin: 2em 0 0.5em;
    padding-bottom: 0.2em;
    border-bottom: 2px solid #1a1a1a;
  }}
  h3 {{
    font-size: 1.2em;
    font-weight: 600;
    margin: 1.5em 0 0.4em;
  }}
  p {{ margin: 0.8em 0; text-align: justify; }}
  .subtitle {{
    text-align: center;
    font-size: 1.05em;
    color: #444;
    margin: 0.2em 0;
  }}
  .meta {{
    text-align: center;
    font-size: 0.95em;
    color: #666;
    margin: 0.3em 0;
  }}
  .title-rule {{
    width: 60%;
    margin: 1.5em auto;
    border: none;
    border-top: 1.5px solid #1a1a1a;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 1.2em 0;
    font-size: 0.92em;
  }}
  th, td {{
    padding: 0.5em 0.8em;
    text-align: right;
    border-bottom: 1px solid #ddd;
  }}
  th {{
    font-weight: 600;
    border-bottom: 2px solid #1a1a1a;
    background: #f8f8f8;
  }}
  td:first-child, th:first-child {{ text-align: left; }}
  tr:hover {{ background: #f5f5f5; }}
  .highlight {{ background: #f0f0f0; font-weight: 600; }}
  code {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82em;
    background: #f4f4f4;
    padding: 0.15em 0.4em;
    border-radius: 3px;
  }}
  pre {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78em;
    background: #f8f8f8;
    border: 1px solid #e0e0e0;
    padding: 1em 1.2em;
    overflow-x: auto;
    line-height: 1.5;
    margin: 1em 0;
  }}
  .fig-caption {{
    text-align: center;
    font-size: 0.9em;
    font-style: italic;
    color: #555;
    margin: -0.5em 0 1.5em;
  }}
  .exercise {{
    background: #fafafa;
    border-left: 3px solid #1a1a1a;
    padding: 0.8em 1.2em;
    margin: 1em 0;
  }}
  .exercise strong {{ display: block; margin-bottom: 0.3em; }}
  ol.refs {{
    font-size: 0.92em;
    padding-left: 1.5em;
  }}
  ol.refs li {{ margin: 0.6em 0; }}
  @media print {{
    body {{ font-size: 12pt; max-width: none; padding: 0; }}
    img {{ max-width: 100% !important; page-break-inside: avoid; }}
    h2 {{ page-break-before: always; }}
    h2:first-of-type {{ page-break-before: auto; }}
  }}
</style>
</head>
<body>

<!-- ═══════════════════════════════════════════════════════════════════ -->
<!-- 1. TITLE PAGE                                                      -->
<!-- ═══════════════════════════════════════════════════════════════════ -->

<h1>Time-Series Forecasting of Retail Sales</h1>
<p class="subtitle">A Tutorial Applying Montero-Manso &amp; Hyndman (2021)<br>
to Daily Sales Data from Retail client</p>
<hr class="title-rule">
<p class="meta"><strong>Manas Raman Acharya</strong></p>
<p class="meta">APPM/STAT 4720/5720 — Statistical and Machine Learning Methods for Time Series</p>
<p class="meta">University of Colorado Boulder</p>
<p class="meta">Spring 2025</p>
<p class="meta" style="margin-top:1em;">
  Data Source: Retail client<br>
  Daily POS records, January 1 – December 31, 2025
</p>

<!-- ═══════════════════════════════════════════════════════════════════ -->
<!-- 2. INTRODUCTION                                                    -->
<!-- ═══════════════════════════════════════════════════════════════════ -->

<h2>1. Introduction</h2>

<p>
Retail client is a family-owned convenience and liquor store located at
A small business. Like thousands of similar small
retailers across the United States, the store manages a diverse product mix —
beer, liquor, wine, cigarettes, beverages, and snack items — with thin margins
and highly variable daily demand. For a business of this scale, even modest
improvements in sales forecasting can translate directly into better inventory
management, reduced waste, and more efficient staffing decisions.
</p>

<p>
This tutorial develops and compares multiple time-series forecasting models
using a full year of daily point-of-sale (POS) data from Retail client.
The dataset comprises 365 daily observations (January 1 – December 31, 2025)
with gross sales, net sales, payment breakdowns, and estimated departmental
revenue splits. This rich, real-world dataset provides an ideal testbed for
exploring the practical challenges of retail forecasting: strong day-of-week
effects, holiday spikes, seasonal trends, and the interplay between multiple
correlated product categories.
</p>

<p>
Our methodological framework follows Montero-Manso and Hyndman (2021), who
established two foundational principles for forecasting collections of
related time series. First, <em>global models</em> — trained across multiple
series simultaneously — can outperform traditional local (per-series) models
by leveraging shared patterns across series. Second, <em>ensemble methods</em>
that combine diverse forecasters (statistical and machine learning) tend to
produce more robust predictions than any single model. Their Feature-based
FORecast Model Averaging (FFORMA) approach won the M4 forecasting competition
by implementing exactly these ideas.
</p>

<p>
We apply these principles step by step: beginning with exploratory analysis
to understand the data's structure, engineering features informed by the
paper's recommendations, fitting baseline statistical models (naive methods,
ARIMA), training machine learning models (linear regression, random forests,
gradient boosting), constructing a global model across product categories,
and finally building ensemble forecasts. Each step is accompanied by code,
visualizations, and interpretation — making this document a self-contained,
reproducible tutorial.
</p>

<!-- ═══════════════════════════════════════════════════════════════════ -->
<!-- 3. DATA DESCRIPTION                                                -->
<!-- ═══════════════════════════════════════════════════════════════════ -->

<h2>2. Data Description</h2>

<h3>2.1 Source Reports</h3>

<p>
The dataset originates from three POS reports exported from Retail client
Liquor's register system:
</p>

<p>
<strong>Sales by Date</strong> (<code>sales_sales_by_date.csv</code>):
365 daily records with gross total, net sales (after tax), credit card vs.
cash breakdown, tax collected, day of week, month, and a weekend indicator.
This is the primary forecasting target.
</p>

<p>
<strong>Daily by Department</strong> (<code>sales_daily_by_dept.csv</code>):
365 daily records with estimated revenue splits across six departments — beer,
liquor, cigarettes, wine, beverages, and other. These estimates are derived from
category-level sales proportions and enable department-level analysis.
</p>

<p>
<strong>Department Summary</strong> (<code>sales_dept_summary.csv</code>):
Annual aggregates for 11 product categories including quantity sold, revenue,
cost, profit, profit margin, and revenue share. This provides the strategic
overview of the store's product mix.
</p>

<h3>2.2 Key Statistics</h3>

<p>
The table below summarizes the central tendency and dispersion of daily
net sales and each estimated department series across all 365 days:
</p>

<table>
  <thead>
    <tr><th>Series</th><th>Mean</th><th>Std Dev</th><th>Min</th><th>Max</th></tr>
  </thead>
  <tbody>
    {stat_rows}
  </tbody>
</table>

<p>
The annual gross total is <strong>$1,354,857.16</strong>, with liquor
(43.9% of revenue) and beer (37.7%) dominating the product mix.
Average daily net sales of $3,460 exhibit a coefficient of variation
of 23.9%, reflecting substantial day-to-day demand variability.
</p>

<h3>2.3 Exploratory Visualizations</h3>

{fig1}
<p class="fig-caption">Figure 1. Daily net sales time series with 7-day rolling mean and
average sales by day of week. Friday is the highest-revenue day (+57% vs. Monday).</p>

{fig2}
<p class="fig-caption">Figure 2. Monthly averages show mild seasonality (July peak, January trough),
while the boxplot reveals Friday and Saturday have both higher medians and wider variance.</p>

{fig3}
<p class="fig-caption">Figure 3. Stacked area chart of daily departmental revenue and annual
revenue by department with profit margins. Liquor and beer account for 82% of revenue,
but beverages and miscellaneous items carry margins above 70%.</p>

<!-- ═══════════════════════════════════════════════════════════════════ -->
<!-- 4. METHODOLOGY                                                     -->
<!-- ═══════════════════════════════════════════════════════════════════ -->

<h2>3. Methodology</h2>

<h3>3.1 Feature Engineering</h3>

<p>
Following the feature-based framework of Montero-Manso and Hyndman (2021),
we construct a feature matrix for each target series. Each feature captures
a distinct aspect of the time-series structure:
</p>

<p><strong>Lag features</strong> encode autoregressive memory at multiple horizons:</p>
$$
x_{{\\text{{lag}}_k}}(t) = y(t - k), \\quad k \\in \\{{1, 2, 7, 14\\}}
$$
<p>
Lag-1 and lag-2 capture short-term momentum. Lag-7 captures weekly periodicity
(the dominant cycle in this data). Lag-14 captures biweekly patterns potentially
linked to pay cycles.
</p>

<p><strong>Rolling statistics</strong> smooth daily noise to reveal trend and volatility:</p>
$$
\\bar{{y}}_w(t) = \\frac{{1}}{{w}} \\sum_{{i=1}}^{{w}} y(t - i), \\quad
s_w(t) = \\sqrt{{\\frac{{1}}{{w-1}} \\sum_{{i=1}}^{{w}} \\left(y(t-i) - \\bar{{y}}_w(t)\\right)^2}}
$$
<p>
We compute rolling means with windows $w = 7$ (weekly trend) and $w = 30$
(monthly trend), plus a rolling standard deviation with $w = 7$ as a
volatility indicator.
</p>

<p><strong>Calendar features</strong> encode the strong temporal effects identified in the EDA:</p>
$$
\\text{{dow}}(t) \\in \\{{0, 1, \\ldots, 6\\}}, \\quad
\\text{{month}}(t) \\in \\{{1, 2, \\ldots, 12\\}}
$$
<p>
Binary indicators for weekends, Fridays, and Saturdays isolate the
day-of-week effect. A holiday indicator flags 11 major US dates
(New Year's, July 4th, Thanksgiving, Christmas Eve/Day, etc.).
</p>

<p><strong>Interaction feature</strong> captures the amplification of weekend effects
during high-trend periods:</p>
$$
x_{{\\text{{interact}}}}(t) = \\mathbb{{1}}_{{\\text{{weekend}}}}(t) \\cdot \\bar{{y}}_7(t)
$$

<h3>3.2 Train/Test Split</h3>

<p>
We use a temporal split to respect the sequential nature of the data:
training on January 30 – October 31 (275 days, after accounting for lag/rolling
warm-up) and testing on November 1 – December 31 (61 days). The test period
intentionally includes Thanksgiving and the December holiday season — the most
challenging and commercially important forecasting window.
</p>

<h3>3.3 Baseline Models</h3>

<p><strong>Naive forecast:</strong> The simplest benchmark — tomorrow's sales equal today's:</p>
$$\\hat{{y}}(t) = y(t - 1)$$

<p><strong>Seasonal naive:</strong> Predict the value from the same weekday last week:</p>
$$\\hat{{y}}(t) = y(t - 7)$$

<p><strong>7-day moving average:</strong> A smoothed estimate of the recent level:</p>
$$\\hat{{y}}(t) = \\frac{{1}}{{7}} \\sum_{{i=1}}^{{7}} y(t - i)$$

<p><strong>ARIMA(7,1,1):</strong> An autoregressive integrated moving average model with
7 AR terms (capturing weekly structure), first-order differencing (removing
trend), and 1 MA term (smoothing residual shocks):</p>
$$
(1 - \\phi_1 B - \\phi_2 B^2 - \\cdots - \\phi_7 B^7)(1 - B) y_t = (1 + \\theta_1 B) \\varepsilon_t
$$
<p>where $B$ is the backshift operator and $\\varepsilon_t \\sim \\text{{WN}}(0, \\sigma^2)$.</p>

<h3>3.4 Machine Learning Models</h3>

<p><strong>Linear regression:</strong> A simple linear mapping from features to target,
serving as a baseline for the ML models:</p>
$$\\hat{{y}} = \\mathbf{{x}}^\\top \\boldsymbol{{\\beta}} + \\beta_0$$

<p><strong>Random Forest</strong> (Breiman, 2001): An ensemble of 500 decision trees,
each trained on a bootstrap sample with random feature subsets. The final
prediction is the average across all trees:</p>
$$\\hat{{y}} = \\frac{{1}}{{T}} \\sum_{{t=1}}^{{T}} h_t(\\mathbf{{x}})$$
<p>Hyperparameters: <code>max_depth=6</code>, <code>min_samples_leaf=5</code>.</p>

<p><strong>Gradient Boosting</strong> (Friedman, 2001): Sequentially fits small decision
trees to the residuals of the current ensemble, minimizing squared error
via gradient descent in function space:</p>
$$\\hat{{y}}^{{(m)}} = \\hat{{y}}^{{(m-1)}} + \\eta \\cdot h_m(\\mathbf{{x}})$$
<p>where $\\eta = 0.04$ is the learning rate. Hyperparameters:
<code>n_estimators=400</code>, <code>max_depth=4</code>, <code>subsample=0.8</code>.</p>

<h3>3.5 Global Model</h3>

<p>
Following Montero-Manso and Hyndman (2021), we train a single Gradient Boosting
model across three series (net sales, beer, liquor) simultaneously. Each series'
feature matrix is augmented with a <code>series_id</code> indicator and the
matrices are stacked row-wise. This allows the model to learn shared patterns
(e.g., common weekly seasonality) while the series identifier enables
series-specific adjustments.
</p>

<h3>3.6 Ensemble</h3>

<p>
We combine the ARIMA and Gradient Boosting forecasts via a simple weighted average:
</p>
$$\\hat{{y}}_{{\\text{{ens}}}}(t) = w_1 \\cdot \\hat{{y}}_{{\\text{{ARIMA}}}}(t) + w_2 \\cdot \\hat{{y}}_{{\\text{{GB}}}}(t), \\quad w_1 + w_2 = 1$$
<p>
We evaluate three weight combinations: (0.3, 0.7), (0.5, 0.5), and (0.7, 0.3).
</p>

<h3>3.7 Evaluation Metrics</h3>

<p>We report three complementary accuracy measures:</p>

<p><strong>Mean Absolute Error (MAE):</strong> Interpretable in dollar terms.</p>
$$\\text{{MAE}} = \\frac{{1}}{{n}} \\sum_{{i=1}}^{{n}} |y_i - \\hat{{y}}_i|$$

<p><strong>Root Mean Squared Error (RMSE):</strong> Penalizes large errors more heavily.</p>
$$\\text{{RMSE}} = \\sqrt{{\\frac{{1}}{{n}} \\sum_{{i=1}}^{{n}} (y_i - \\hat{{y}}_i)^2}}$$

<p><strong>Symmetric Mean Absolute Percentage Error (sMAPE):</strong> Scale-independent,
enabling comparison across series of different magnitudes.</p>
$$\\text{{sMAPE}} = \\frac{{200}}{{n}} \\sum_{{i=1}}^{{n}} \\frac{{|y_i - \\hat{{y}}_i|}}{{|y_i| + |\\hat{{y}}_i|}}$$

<!-- ═══════════════════════════════════════════════════════════════════ -->
<!-- 5. RESULTS                                                         -->
<!-- ═══════════════════════════════════════════════════════════════════ -->

<h2>4. Results</h2>

<h3>4.1 Model Comparison</h3>

<p>
The table below presents the test-set performance (November 1 – December 31)
of all models on net sales:
</p>

<table>
  <thead>
    <tr><th>Model</th><th>MAE ($)</th><th>RMSE ($)</th><th>sMAPE (%)</th></tr>
  </thead>
  <tbody>
    <tr><td colspan="4" style="font-weight:600; background:#f0f0f0;">Baselines</td></tr>
    <tr><td>Naive (lag-1)</td><td>803.01</td><td>1,146.31</td><td>21.29</td></tr>
    <tr><td>Seasonal Naive (lag-7)</td><td>670.98</td><td>987.94</td><td>18.13</td></tr>
    <tr><td>7-Day Moving Average</td><td>705.40</td><td>964.84</td><td>19.23</td></tr>
    <tr><td>ARIMA(7,1,1)</td><td>646.33</td><td>960.10</td><td>17.42</td></tr>
    <tr><td colspan="4" style="font-weight:600; background:#f0f0f0;">Machine Learning</td></tr>
    <tr><td>Linear Regression</td><td>500.31</td><td>851.55</td><td>13.07</td></tr>
    <tr><td>Random Forest</td><td>596.32</td><td>963.59</td><td>15.59</td></tr>
    <tr class="highlight"><td>Gradient Boosting</td><td>494.20</td><td>867.58</td><td>12.99</td></tr>
    <tr><td colspan="4" style="font-weight:600; background:#f0f0f0;">Ensemble (ARIMA + GB)</td></tr>
    <tr><td>30% ARIMA / 70% GB</td><td>506.59</td><td>871.29</td><td>13.46</td></tr>
    <tr><td>50% ARIMA / 50% GB</td><td>540.97</td><td>885.73</td><td>14.47</td></tr>
    <tr><td>70% ARIMA / 30% GB</td><td>579.91</td><td>909.27</td><td>15.58</td></tr>
    <tr><td colspan="4" style="font-weight:600; background:#f0f0f0;">Global Model</td></tr>
    <tr><td>Global GB (net_sales)</td><td>487.40</td><td>—</td><td>—</td></tr>
    <tr><td>Global GB (est_beer)</td><td>212.38</td><td>—</td><td>—</td></tr>
    <tr><td>Global GB (est_liquor)</td><td>222.61</td><td>—</td><td>—</td></tr>
  </tbody>
</table>

<h3>4.2 Baseline Forecasts</h3>

{fig4}
<p class="fig-caption">Figure 4. Baseline model forecasts vs. actual net sales over the
Nov–Dec test period. ARIMA(7,1,1) tracks the weekly pattern but misses holiday spikes.
Residuals show systematic under-prediction around Thanksgiving and Christmas.</p>

<h3>4.3 ML Model Performance</h3>

{fig5}
<p class="fig-caption">Figure 5. ML model forecasts, Random Forest feature importances, and
predicted-vs-actual scatter plots. Gradient Boosting achieves the tightest fit
(R² = 0.315), with lag-7 dominating RF feature importance at 58%.</p>

<h3>4.4 Global Model & Ensemble</h3>

{fig6}
<p class="fig-caption">Figure 6. Top: local vs. global Gradient Boosting forecasts for beer
and liquor. Bottom: ensemble variants for net sales. The global model performs
comparably to local models, confirming cross-series transfer learning is viable.</p>

<h3>4.5 Discussion</h3>

<p>
Three findings stand out from these results, each connecting directly to
Montero-Manso and Hyndman (2021):
</p>

<p>
<strong>Feature-based ML models substantially outperform traditional statistical methods.</strong>
Gradient Boosting reduces MAE by 24% relative to ARIMA (from $646 to $494). The
engineered features — particularly lag-7 (which captures weekly periodicity),
the weekend indicators, and the holiday flag — provide information that ARIMA's
autoregressive structure cannot directly incorporate. This aligns with the
paper's emphasis on feature extraction as a critical step in modern forecasting.
</p>

<p>
<strong>Global models are competitive with local models.</strong> The global
Gradient Boosting model, trained across net sales, beer, and liquor
simultaneously, achieves MAE of $487 on net sales — slightly better than the
local model's $494. For liquor, the global model improves MAE by 6.5%.
This confirms the paper's finding that related series can share learnable
structure, particularly when they exhibit common seasonality and calendar effects.
</p>

<p>
<strong>Ensemble gains depend on model diversity.</strong> In our case, the 30/70
ARIMA/GB blend ($507 MAE) does not improve over pure Gradient Boosting ($494).
This contrasts with the M4 competition results where ensembles consistently
helped. The explanation is that our GB model's feature set already subsumes
ARIMA's autoregressive structure (via lag features), limiting the diversity
of errors that ensembling can exploit. This illustrates an important nuance:
ensembles benefit from combining models with <em>uncorrelated</em> errors, not
merely different models.
</p>

<!-- ═══════════════════════════════════════════════════════════════════ -->
<!-- 6. CONCLUSION                                                      -->
<!-- ═══════════════════════════════════════════════════════════════════ -->

<h2>5. Conclusion</h2>

<h3>5.1 Summary of Findings</h3>

<p>
This tutorial demonstrated a complete forecasting workflow — from raw POS
data to production-ready models — for a small retail business. The key
takeaways are: (1) weekly periodicity (lag-7) is the single most important
predictor, accounting for 58% of Random Forest feature importance;
(2) calendar features (day-of-week, holidays) provide the next tier of
predictive power; (3) Gradient Boosting with engineered features achieves
the best overall accuracy (MAE = $494, sMAPE = 13.0%); and (4) global
models trained across related product series can match or exceed local
model performance.
</p>

<h3>5.2 Limitations</h3>

<p>
Several limitations should be noted. First, the data comes from a single store,
so the models and findings may not generalize to other locations with different
customer demographics, competitive environments, or product mixes. Second, the
departmental revenue splits (beer, liquor, etc.) are <em>estimated</em> from
category proportions rather than exact per-item daily totals; this introduces
measurement noise that may attenuate department-level model performance.
Third, we have only one year of data, preventing us from modeling year-over-year
trends or testing the models' ability to generalize across years. Finally, the
ensemble approach tested here was limited to simple weighted averaging; more
sophisticated meta-learning approaches like FFORMA could yield further gains.
</p>

<h3>5.3 Future Work</h3>

<p>
Several extensions would strengthen this analysis. Incorporating external
variables — weather data, local events, promotional calendars — could
improve holiday and anomaly prediction. Testing neural network architectures
(LSTM, Temporal Fusion Transformers) would benchmark deep learning against
the tree-based models used here. Extending the dataset to multiple years
would enable proper seasonal decomposition and cross-year validation.
Finally, implementing the full FFORMA pipeline with learned combination
weights (rather than fixed weights) would more faithfully replicate
Montero-Manso and Hyndman's methodology.
</p>

<!-- ═══════════════════════════════════════════════════════════════════ -->
<!-- 7. EXERCISES                                                       -->
<!-- ═══════════════════════════════════════════════════════════════════ -->

<h2>6. Exercises</h2>

<div class="exercise">
<strong>Exercise 1: Feature Ablation</strong>
Remove the holiday indicator feature from the feature matrix and re-train
the Gradient Boosting model. How much does MAE increase on the test set?
Which specific dates account for most of the degradation? What does this
tell you about the importance of domain knowledge in feature engineering?
</div>

<div class="exercise">
<strong>Exercise 2: Alternative Train/Test Split</strong>
Change the test set to August–September instead of November–December.
Does the relative ranking of models change? Why might the holiday-heavy
November–December period favor certain model types over others?
</div>

<div class="exercise">
<strong>Exercise 3: Expanding the Global Model</strong>
Add <code>est_cigarettes</code>, <code>est_wine</code>, and
<code>est_beverage</code> to the global model (6 series total). Does the
global model improve or degrade for the original three series? At what point
might adding dissimilar series hurt global model performance?
</div>

<div class="exercise">
<strong>Exercise 4: Optimal Ensemble Weights</strong>
Instead of testing three fixed weight combinations, write a loop that
searches over weights from 0.0 to 1.0 in increments of 0.05. Plot MAE
as a function of the ARIMA weight. Is there an interior optimum, or does
one endpoint dominate? Relate your findings to the concept of forecast
diversity discussed by Montero-Manso and Hyndman.
</div>

<div class="exercise">
<strong>Exercise 5: Rolling-Origin Cross-Validation</strong>
Implement a rolling-origin (expanding window) cross-validation for the
Gradient Boosting model. Start with a training window of 90 days and
expand by 30 days each fold. Plot MAE as a function of training set size.
Does performance plateau, or does it continue improving with more data?
What implications does this have for a store that has been open for only
3 months vs. 12 months?
</div>

<!-- ═══════════════════════════════════════════════════════════════════ -->
<!-- 8. REFERENCES                                                      -->
<!-- ═══════════════════════════════════════════════════════════════════ -->

<h2>7. References</h2>

<ol class="refs">
<li>
  Montero-Manso, P., &amp; Hyndman, R. J. (2021). Principles and algorithms
  for forecasting groups of time series: Locality and globality.
  <em>International Journal of Forecasting</em>, 37(4), 1632–1653.
  <a href="https://doi.org/10.1016/j.ijforecast.2021.03.004">doi:10.1016/j.ijforecast.2021.03.004</a>
</li>
<li>
  Box, G. E. P., Jenkins, G. M., Reinsel, G. C., &amp; Ljung, G. M. (2015).
  <em>Time Series Analysis: Forecasting and Control</em> (5th ed.). Wiley.
</li>
<li>
  Breiman, L. (2001). Random forests.
  <em>Machine Learning</em>, 45(1), 5–32.
  <a href="https://doi.org/10.1023/A:1010933404324">doi:10.1023/A:1010933404324</a>
</li>
<li>
  Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine.
  <em>Annals of Statistics</em>, 29(5), 1189–1232.
</li>
<li>
  Hyndman, R. J., &amp; Athanasopoulos, G. (2021).
  <em>Forecasting: Principles and Practice</em> (3rd ed.). OTexts.
  <a href="https://otexts.com/fpp3/">otexts.com/fpp3</a>
</li>
<li>
  Makridakis, S., Spiliotis, E., &amp; Assimakopoulos, V. (2020).
  The M4 Competition: 100,000 time series and 61 forecasting methods.
  <em>International Journal of Forecasting</em>, 36(1), 54–74.
</li>
</ol>

</body>
</html>"""

# ── Write HTML ────────────────────────────────────────────────────────────────

with open("tutorial.html", "w", encoding="utf-8") as f:
    f.write(html)

print("=" * 70)
print("  PHASE 7 — TUTORIAL DOCUMENT GENERATED")
print("=" * 70)
print(f"\n  Output: tutorial.html")
print(f"  Size:   {os.path.getsize('tutorial.html') / 1024:.0f} KB")
print(f"  Figures embedded as base64 (self-contained)")
print(f"\n  Open in any browser to view.")
print(f"\n{'=' * 70}\n")
