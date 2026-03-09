# Factor Lifecycle & Regime-Conditional Decay (FADE)

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan phase-by-phase.

**Goal:** Determine whether alpha factors have predictable lifespans and whether market regimes modulate their decay rates, with crowding proxies as leading indicators.

**Architecture:** Rolling IC time series construction over multiple well-known factors, followed by regime identification via HMM/changepoint detection, regime-conditional decay curve fitting, crowding proxy evaluation, and integrated out-of-sample validation.

**Tech Stack:** Python 3.10+, pandas, numpy, statsmodels, scipy, hmmlearn, ruptures, scikit-learn, matplotlib, seaborn, yfinance, pandas-datareader

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Research Hypotheses](#2-research-hypotheses)
3. [Data Sources](#3-data-sources)
4. [Methodology Deep-Dive](#4-methodology-deep-dive)
5. [Phase Breakdown](#5-phase-breakdown)
6. [File Structure](#6-file-structure)
7. [Progress Tracker](#7-progress-tracker)
8. [Key Risks & Mitigations](#8-key-risks--mitigations)
9. [Pipeline Execution Order](#9-pipeline-execution-order)

---

## 1. Project Overview

### Title
**Factor Lifecycle & Regime-Conditional Decay (FADE)**

### Motivation
Quantitative alpha factors are widely treated as stationary signals in portfolio construction and risk management. In practice, factors undergo lifecycle dynamics: they are discovered (birth), generate excess returns (maturity), attract capital inflows (crowding), and eventually lose predictive power (decay). Ignoring this non-stationarity leads to:
- Overstated backtested Sharpe ratios that fail to replicate out-of-sample
- Allocation to decayed factors that no longer compensate for risk
- Inability to time factor rotation strategies

This project builds a rigorous empirical framework to detect, model, and forecast factor decay by integrating IC time series analysis, regime identification, and crowding proxies.

### Research Questions
1. Can we model the **lifecycle** of an alpha factor (birth, maturity, decay) using its rolling Information Coefficient (IC) time series?
2. Does **market regime** (identified via Hidden Markov Models or changepoint detection) significantly modulate the rate at which a factor's IC decays?
3. Can **crowding proxies** (e.g., factor return skewness shifts, short-interest concentration, pairwise return correlation among factor-heavy names) serve as statistically significant leading indicators of IC decay onset?

### Hypotheses (Informal Summary)
- Factor IC time series are non-stationary and exhibit structural breaks consistent with lifecycle dynamics.
- Decay rates are regime-dependent: factors decay faster in high-volatility / risk-off regimes.
- Crowding proxies Granger-cause IC deterioration with 1-6 month lead times.

---

## 2. Research Hypotheses

All hypotheses are stated in terms of formal null (H0) and alternative (H1) specifications.

### H1: Factor IC Non-Stationarity

**H0:** The rolling IC time series of a given alpha factor is stationary (no unit root, no structural break).

$$H_0: \text{ADF test statistic} < \text{critical value (reject unit root)} \;\wedge\; \text{No structural break detected by PELT at } p < 0.05$$

**H1:** The rolling IC time series is non-stationary and contains at least one structural break.

$$H_1: \text{ADF test fails to reject unit root} \;\lor\; \text{PELT detects} \geq 1 \text{ changepoint at } p < 0.05$$

**Test:** Augmented Dickey-Fuller test for unit root; PELT algorithm for changepoint detection. Report ADF test statistic, p-value, and number/location of changepoints.

### H2: IC Decay Follows Exponential Model

**H0:** The IC time series of a mature factor cannot be fit by an exponential decay model better than a constant (flat) model.

$$H_0: \text{IC}(t) = \mu + \epsilon_t \quad (\text{constant model})$$

**H1:** An exponential decay model provides a statistically superior fit.

$$H_1: \text{IC}(t) = A \cdot e^{-\lambda t} + c + \epsilon_t \quad \text{with } \lambda > 0$$

**Test:** Likelihood ratio test comparing constant vs. exponential decay model. Report LR statistic, p-value, estimated half-life $t_{1/2} = \ln(2)/\lambda$, and $R^2$ improvement.

### H3: Regime-Dependent Decay Rates

**H0:** The decay rate $\lambda$ is equal across all identified market regimes.

$$H_0: \lambda_{\text{regime}_1} = \lambda_{\text{regime}_2} = \cdots = \lambda_{\text{regime}_K}$$

**H1:** At least one regime has a significantly different decay rate.

$$H_1: \exists\; i \neq j \;\text{s.t.}\; \lambda_{\text{regime}_i} \neq \lambda_{\text{regime}_j}$$

**Test:** Fit exponential decay models separately within each regime. Use Welch's t-test (2 regimes) or one-way ANOVA with Games-Howell post-hoc (3+ regimes) on regime-specific $\hat{\lambda}$ estimates across factors. Report t-statistic or F-statistic, p-value, and Cohen's d effect size. Apply Benjamini-Hochberg-Yekutieli (BHY) correction for multiple comparisons.

### H4: Crowding Proxies as Leading Indicators

**H0:** Crowding proxy time series do not Granger-cause IC deterioration at any lag from 1 to 6 months.

$$H_0: \text{Crowding}_{t-k} \text{ does not Granger-cause } \Delta\text{IC}_t \;\forall\; k \in \{1, 2, \ldots, 6\}$$

**H1:** At least one crowding proxy Granger-causes IC deterioration at some lag $k$.

$$H_1: \exists\; k \in \{1, \ldots, 6\} \;\text{s.t.}\; \text{Crowding}_{t-k} \text{ Granger-causes } \Delta\text{IC}_t$$

**Test:** Granger causality test (F-test variant from statsmodels). Report F-statistic, p-value per lag, and optimal lag via BIC. Apply BHY correction across all (proxy, lag) combinations.

### H5: Integrated Predictive Model Out-of-Sample

**H0:** A model combining regime labels and crowding proxies does not predict future IC decay better than a naive trailing-mean IC forecast.

$$H_0: \text{RMSE}_{\text{integrated}} \geq \text{RMSE}_{\text{naive}}$$

**H1:** The integrated model achieves lower out-of-sample RMSE.

$$H_1: \text{RMSE}_{\text{integrated}} < \text{RMSE}_{\text{naive}}$$

**Test:** Walk-forward out-of-sample evaluation. Diebold-Mariano test for forecast comparison. Report DM statistic, p-value, and RMSE ratio.

---

## 3. Data Sources

### 3.1 Required Datasets

| Dataset | Description | Frequency | Required Fields | Time Range |
|---------|-------------|-----------|-----------------|------------|
| Equity Returns | Individual stock returns for IC computation | Daily/Monthly | ticker, date, return | 2000-2025 |
| Factor Exposures | Cross-sectional factor scores | Monthly | ticker, date, factor_name, factor_score | 2000-2025 |
| Market Returns & VIX | Market-level data for regime identification | Daily | date, mkt_return, vix_close | 2000-2025 |
| Fama-French Factors | FF3/FF5 + Momentum factor returns | Daily/Monthly | date, Mkt-RF, SMB, HML, RMW, CMA, Mom, RF | 2000-2025 |
| Short Interest | Aggregate short interest for crowding proxy | Bi-weekly/Monthly | ticker, date, short_interest_ratio | 2010-2025 |
| Fund Holdings (13F) | Institutional position overlap | Quarterly | fund_id, ticker, date, shares_held | 2005-2025 |

### 3.2 Suggested Free/Accessible Sources

| Source | Datasets Available | Access Method | Cost |
|--------|-------------------|---------------|------|
| **Kenneth French Data Library** | FF3, FF5, Momentum, industry portfolios, 25 size/value portfolios | Direct CSV download via `pandas_datareader` | Free |
| **yfinance** | Daily equity prices, VIX (^VIX), market indices | `yfinance` Python API | Free |
| **Sharadar (Nasdaq Data Link)** | Point-in-time S&P 500 constituent history, equity fundamentals, price data | `nasdaqdatalink` Python package: `import nasdaqdatalink; nasdaqdatalink.get_table('SHARADAR/SEP')` — requires free API key from data.nasdaq.com | Free tier available (row limits apply) |
| **Tiingo** | Historical equity prices with point-in-time ticker universe, delisted stocks included | `tiingo` Python package or REST API with free API key from tiingo.com | Free tier available (50 tickers/month on free plan; paid plans for full universe) |
| **WRDS (via institution)** | CRSP (returns), Compustat (fundamentals), 13F (holdings), OptionMetrics | SQL/Python API with academic subscription | Institutional |
| **OpenBB** | Equity prices, short interest, analyst estimates | `openbb` Python SDK | Free tier available |
| **FRED (Federal Reserve)** | VIX, yield curve, credit spreads, macro indicators | `pandas_datareader` or `fredapi` | Free |
| **SEC EDGAR** | 13F filings for position overlap proxy | EDGAR XBRL API | Free |
| **Simulated / Synthetic** | Fallback: simulated factor returns with known decay profiles for validation | Generated in Phase 0 | Free |

### 3.3 Data Schema

#### `equity_returns.parquet`
```
Schema:
  ticker       : str       # e.g., "AAPL"
  date         : datetime  # end-of-month or daily date
  ret          : float64   # simple return (not log)
  mkt_cap      : float64   # market capitalization in USD (for universe filtering)
  sector       : str       # GICS sector
```

#### `factor_scores.parquet`
```
Schema:
  ticker       : str       # e.g., "AAPL"
  date         : datetime  # end-of-month date
  factor_name  : str       # e.g., "value_ep", "momentum_12_1", "quality_roe"
  factor_score : float64   # cross-sectional z-score (winsorized at +/-3)
  raw_value    : float64   # raw fundamental/technical value before standardization
```

#### `market_regime_inputs.parquet`
```
Schema:
  date         : datetime  # daily date
  mkt_return   : float64   # market excess return
  vix_close    : float64   # VIX closing level
  term_spread  : float64   # 10Y - 2Y treasury spread
  credit_spread: float64   # BAA - AAA spread
  realized_vol : float64   # 21-day realized volatility of S&P 500
```

#### `ff_factors.parquet`
```
Schema:
  date         : datetime  # daily or monthly date
  mkt_rf       : float64   # market excess return
  smb          : float64   # small minus big
  hml          : float64   # high minus low (value)
  rmw          : float64   # robust minus weak (profitability)
  cma          : float64   # conservative minus aggressive (investment)
  mom          : float64   # momentum (winners minus losers)
  rf           : float64   # risk-free rate
```

#### `crowding_proxies.parquet`
```
Schema:
  date            : datetime  # monthly date
  factor_name     : str       # factor the proxy refers to
  proxy_name      : str       # e.g., "return_skew", "position_overlap", "flow_concentration"
  proxy_value     : float64   # standardized proxy value
```

---

## 4. Methodology Deep-Dive

### 4.1 IC and ICIR Computation

**Information Coefficient (IC):** The rank (Spearman) correlation between cross-sectional factor scores at time $t$ and forward returns over horizon $h$:

$$\text{IC}_t = \text{corr}_{\text{Spearman}}\left(\text{FactorScore}_{i,t},\; r_{i,t \to t+h}\right)$$

where $i$ indexes stocks in the eligible universe at time $t$.

**IC Information Ratio (ICIR):**

$$\text{ICIR} = \frac{\overline{\text{IC}}}{\sigma(\text{IC})}$$

computed over a rolling window of $W$ periods.

**Rolling Window Choices:**
- **Primary:** 36-month rolling window (captures full business cycle, sufficient sample for correlation stability)
- **Sensitivity checks:** 12-month (responsive but noisy), 24-month, 48-month, 60-month
- **For regime-conditional analysis (Phase 3):** primary window is reduced to 12 months to avoid cross-regime contamination. The 36-month window is retained as a sensitivity check only.
- **Forward return horizons:** 1-month (primary), 3-month, 6-month, 12-month

**Universe Filtering:**
- Include only common stocks (share code 10, 11 in CRSP; or primary equity listing)
- Exclude stocks with market cap below 20th percentile of NYSE stocks (avoid microcaps)
- Require at least 200 stocks per cross-section for IC to be meaningful
- Winsorize factor scores at +/-3 standard deviations to limit outlier influence
- Exclude stocks with fewer than 12 months of return history (survivorship filter)

**Factors to Evaluate (minimum set):**

| Factor Name | Construction | Expected Lifecycle Pattern |
|-------------|-------------|---------------------------|
| `value_ep` | Earnings/Price ratio (trailing 12m EPS / price) | Slow decay; regime-sensitive |
| `value_bp` | Book/Price ratio | Slow decay; structural shift post-2010 |
| `momentum_12_1` | 12-month return skipping most recent month | Moderate decay; crash-sensitive |
| `quality_roe` | Return on equity (trailing) | Slow decay; defensive in risk-off |
| `size_lnmcap` | Log market cap (inverted: small = high score) | Very slow decay / near-permanent |
| `low_vol` | Inverse of 60-day realized volatility | Moderate decay; crowding-sensitive |
| `short_term_rev` | 1-month return (inverted) | Fast decay; regime-sensitive |
| `earnings_revision` | 3-month change in consensus EPS estimate | Moderate decay; data-availability-dependent |

### 4.2 IC Decay Curve Fitting

**Exponential Decay Model:**

$$\text{IC}(t) = A \cdot e^{-\lambda t} + c + \epsilon_t$$

where:
- $A$ = initial IC amplitude (IC at factor maturity)
- $\lambda$ = decay rate (units: per month)
- $c$ = asymptotic IC level (may be non-zero if factor retains residual premium)
- $\epsilon_t \sim N(0, \sigma^2)$

**Half-Life Estimation:**

$$t_{1/2} = \frac{\ln(2)}{\lambda}$$

**Fitting Procedure:**
1. Identify the peak IC period using a rolling 12-month mean IC. The peak is defined as the month where the 12-month trailing mean IC reaches its maximum.
2. Extract the post-peak IC time series.
3. Fit the exponential decay model via nonlinear least squares (`scipy.optimize.curve_fit`) with bounds: $A > 0$, $\lambda > 0$, $c \in [-0.1, 0.1]$.
4. Compute $R^2$ of the decay fit against a constant model (flat at post-peak mean IC).
5. Conduct likelihood ratio test comparing exponential decay vs. constant model (2 additional parameters: $A$, $\lambda$).
6. Bootstrap 95% confidence intervals on $\hat{\lambda}$ and $\hat{t}_{1/2}$ via block bootstrap (block length = 6 months to preserve autocorrelation).

**Alternative Models for Robustness:**
- Linear decay: $\text{IC}(t) = A - \beta t + \epsilon_t$
- Logistic decay: $\text{IC}(t) = \frac{A}{1 + e^{\lambda(t - t_0)}} + c$
- Model comparison via AIC/BIC

### 4.3 HMM Specification

**Model:** Gaussian Hidden Markov Model applied to market-level features.

**Observable Features (Emission Variables):**
- S&P 500 monthly returns
- VIX monthly average level
- 21-day realized volatility (monthly average)
- Term spread (10Y - 2Y treasury yield)
- Credit spread (BAA - AAA)

All features standardized to zero mean, unit variance before fitting.

**Number of States:**
- **Primary specification:** $K = 2$ states (risk-on / risk-off), interpretable and parsimonious
- **Sensitivity check:** $K = 3$ states (bull / neutral / crisis)
- **Model selection:** Compare $K \in \{2, 3, 4\}$ via BIC; prefer lowest BIC with all states having $\geq 5\%$ occupancy

**Training Window:**
- **In-sample:** 2000-01 to 2017-12 (18 years, includes dot-com bust, GFC, recovery)
- **Out-of-sample:** 2018-01 to 2025-12 (8 years, includes COVID, 2022 drawdown)
- **Walk-forward:** Retrain HMM every 12 months, expanding window, predict next 12 months of regime labels

**HMM Implementation Details:**
- Library: `hmmlearn.GaussianHMM`
- Covariance type: `"full"` (allow correlated emissions)
- Number of EM iterations: 200, convergence tolerance: 1e-4
- Initialize with K-means clustering on features
- Run 20 random restarts, select model with highest log-likelihood
- Extract Viterbi path (most likely state sequence) and posterior state probabilities

**Regime Labeling:**
- After fitting, label states by sorting on mean S&P 500 return within each state: highest mean return = "risk-on" (or "bull"), lowest = "risk-off" (or "crisis")
- Report transition matrix, state duration distribution, and state occupancy percentages

### 4.4 Changepoint Detection

**Algorithm:** PELT (Pruned Exact Linear Time) from the `ruptures` library.

**Application:** Detect structural breaks in the rolling IC time series of each factor.

**Specification:**
- Cost function: `"rbf"` (radial basis function kernel — nonparametric, detects changes in distribution, not just mean)
- Penalty: `pen = np.log(n) * sigma^2` (BIC-type penalty), where $n$ is the number of observations and $\sigma^2$ is estimated from the IC series
- Minimum segment length: 12 months (avoid spurious short-lived changepoints)

**Sensitivity Analysis:**
- Vary penalty multiplier: $\{0.5, 1.0, 1.5, 2.0\} \times \text{BIC penalty}$
- Alternative cost functions: `"l2"` (mean shift), `"normal"` (mean + variance shift)
- Alternative algorithm: BOCPD (Bayesian Online Changepoint Detection) for real-time application
  - Hazard function: constant rate $\lambda = 1/250$ (expected run length of ~250 months)
  - Observation model: Gaussian with conjugate Normal-Inverse-Gamma prior

**Output:**
- List of changepoint locations (month indices) per factor
- Segment-wise mean IC and IC volatility
- Visualization: IC time series with changepoint markers and segment means

### 4.5 Crowding Proxy Construction

Each proxy targets a different mechanism of factor crowding.

| Proxy Name | Construction | Rationale |
|------------|-------------|-----------|
| **Factor Return Skewness** | Rolling 12-month skewness of the factor long-short portfolio return | Crowded factors develop negative skewness as unwinds become correlated; shift from positive to negative skewness signals crowding |
| **Factor Valuation Spread** | Spread in valuation (e.g., P/E) between top and bottom factor quintiles, relative to historical median | Compression of the valuation spread suggests the factor's cheap side is no longer cheap — a sign of capital inflow |
| **Pairwise Return Correlation** | Average pairwise correlation among top-quintile factor stocks (rolling 60-day) | Rising correlation among factor-heavy names suggests common ownership / herding |
| **Short Interest Concentration** | Average short interest ratio of bottom-quintile factor stocks minus top-quintile | If short interest concentrates on the short side of a popular factor, crowding is elevated |
| **Factor Flow Proxy** | Monthly change in AUM of ETFs tracking the factor (e.g., VLUE for value, MTUM for momentum) | Direct measure of capital flowing into factor strategies |

**Standardization:** All proxies are z-scored using an expanding window (to avoid lookahead). Only data available up to time $t$ is used to compute the z-score at time $t$.

### 4.6 Statistical Testing Framework

**Per-Test Specifications:**

| Test | Method | Null | Statistic | Library |
|------|--------|------|-----------|---------|
| IC stationarity | Augmented Dickey-Fuller | IC series has unit root | ADF statistic | `statsmodels.tsa.stattools.adfuller` |
| Decay model comparison | Likelihood ratio test | Constant model adequate | LR = -2(LL_null - LL_alt) ~ chi2(2) | `scipy.stats.chi2` |
| Regime decay rate equality | Welch's t-test (K=2) | Equal decay rates | t-statistic | `scipy.stats.ttest_ind(equal_var=False)` |
| Regime decay rate equality | One-way ANOVA + Games-Howell (K>=3) | Equal decay rates | F-statistic | `scipy.stats.f_oneway` + `scikit_posthocs` |
| Granger causality | VAR-based F-test | No Granger causality | F-statistic per lag | `statsmodels.tsa.stattools.grangercausalitytests` |
| Forecast comparison | Diebold-Mariano test | Equal predictive accuracy | DM statistic | Custom implementation or `dm_test` package |

**Multiple Testing Correction:**

- **Primary method:** Benjamini-Hochberg-Yekutieli (BHY) procedure at FDR = 0.05
  - Chosen because tests are not independent (IC series across factors are correlated)
  - BHY controls FDR under arbitrary dependence
- **Robustness:** Bonferroni correction (conservative upper bound)
- **Reporting:** Always report both raw p-values and BHY-adjusted p-values

**Effect Size Reporting:**
- Cohen's d for two-group comparisons (decay rates across regimes)
- Partial $R^2$ for regression-based tests
- Forecast RMSE ratio for out-of-sample comparisons

### 4.7 Out-of-Sample Validation Design

**Walk-Forward Procedure:**

```
Training window:  [2000-01 ... T_train]
Test window:      [T_train+1 ... T_train+12]

Step 1: T_train = 2017-12 → test on 2018-01 to 2018-12
Step 2: T_train = 2018-12 → test on 2019-01 to 2019-12
...
Step N: T_train = 2024-12 → test on 2025-01 to 2025-12
```

- **Expanding training window:** Each step adds 12 months to the training set (no data is dropped)
- **12-month test window:** Predict IC decay and regime labels 12 months ahead
- **Strictly no lookahead:** All model parameters, regime labels, crowding proxy z-scores, and decay rate estimates are computed using only data available at $T_{\text{train}}$

**Evaluation Metrics:**
- RMSE of IC forecast vs. realized IC
- Directional accuracy: fraction of months where sign of predicted IC change matches realized
- Regime classification accuracy (if ground-truth is defined post-hoc)
- Economic metric: Sharpe ratio of a factor-timing strategy that reduces allocation to factors predicted to decay

**Benchmark Models:**
- Naive trailing-mean IC (last 36-month average IC projected forward)
- Random walk (IC forecast = last observed IC)
- AR(1) model on IC series

---

## 5. Phase Breakdown

### Phase 0: Environment Setup & Data Acquisition

**Objective:** Set up the Python environment, project directory structure, and acquire all required datasets in a clean, reproducible format.

**Tasks:**

1. **Create project directory structure** as specified in the [File Structure](#6-file-structure) section. Create all directories including `data/raw/`, `data/processed/`, `Phase/Phase0/` through `Phase/Phase6/`, `src/factors/`, `src/regime/`, `src/decay/`, `src/utils/`, `notebooks/`, `outputs/figures/`, `outputs/tables/`.

2. **Create `requirements.txt`** with pinned versions:
   ```
   pandas>=2.0
   numpy>=1.24
   scipy>=1.10
   statsmodels>=0.14
   scikit-learn>=1.3
   hmmlearn>=0.3
   ruptures>=1.1
   matplotlib>=3.7
   seaborn>=0.12
   yfinance>=0.2
   pandas-datareader>=0.10
   pyarrow>=12.0
   jupyter>=1.0
   tqdm>=4.65
   ```

3. **Create and activate a virtual environment:**
   ```bash
   python3.10 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

4. **Download Fama-French factor data:**
   - Use `pandas_datareader.data.DataReader("F-F_Research_Data_5_Factors_2x3", "famafrench")` for FF5 (monthly)
   - Use `pandas_datareader.data.DataReader("F-F_Momentum_Factor", "famafrench")` for Momentum
   - Use daily frequency versions for market regime input
   - Save to `data/raw/ff5_monthly.csv`, `data/raw/ff_momentum_monthly.csv`

5. **Download equity price data via yfinance:**
   - Primary approach: Attempt to obtain point-in-time S&P 500 constituent lists. Recommended source: **Sharadar (Nasdaq Data Link, free tier)** — provides historical constituent data with point-in-time accuracy.
   - If Sharadar is unavailable: use **Tiingo** (free tier, historical tickers) as second option.
   - Last resort fallback: use current S&P 500 constituents from yfinance, **but document this explicitly as a known bias source** and add a dedicated robustness check in Phase 1 using the FF 25 size/value portfolios (which are survivorship-bias-free by construction).
   - Download daily adjusted close prices for 2000-01-01 to 2025-12-31.
   - Compute daily and monthly simple returns.
   - Save to `data/raw/equity_prices.parquet`. Record which universe approach was used in `Phase/Phase0/README.md`.

6. **Download VIX and macro data:**
   - VIX: `yfinance.download("^VIX", start="2000-01-01")`
   - Term spread (GS10 - GS2) from FRED via `pandas_datareader`
   - Credit spread (BAA - AAA) from FRED
   - Save to `data/raw/vix_daily.csv`, `data/raw/macro_daily.csv`

7. **Construct factor scores from raw data:**
   - `value_ep`: Trailing 12-month EPS / price (use yfinance financials or synthetic from FF HML returns)
   - `momentum_12_1`: 12-month return minus last 1 month
   - `size_lnmcap`: log(market_cap), inverted
   - `low_vol`: inverse of 60-day realized volatility
   - `short_term_rev`: negative of 1-month return
   - For factors requiring fundamental data not freely available (quality_roe, earnings_revision): use FF factor-mimicking portfolio returns as proxies, or construct from Compustat if WRDS access is available
   - Winsorize at +/-3 SD, cross-sectionally z-score each month
   - Save to `data/processed/factor_scores.parquet`

8. **Build `market_regime_inputs.parquet`:**
   - Merge daily S&P 500 returns, VIX, term spread, credit spread, realized vol
   - Resample to monthly frequency (last business day of month)
   - Save to `data/processed/market_regime_inputs.parquet`

9. **Generate synthetic validation dataset:**
   - Create a synthetic factor IC series with known decay parameters ($A=0.05$, $\lambda=0.02$, $c=0.01$) and regime-modulated decay (regime 1: $\lambda=0.01$, regime 2: $\lambda=0.05$)
   - Purpose: validate that the pipeline can recover known ground-truth parameters
   - Save to `data/processed/synthetic_ic.parquet`

10. **Data availability gate (BLOCKING):**
    Before proceeding to Phase 1, explicitly audit which factors can be constructed from available data. Produce a file `Phase/Phase0/data_availability_gate.md` containing:
    - A table of all 8 planned factors with columns: `Factor | Required Data | Source Available? | Fallback Available? | Decision (Include / Exclude / Use Fallback)`
    - If fewer than 5 factors pass the gate with acceptable construction quality, escalate: either acquire WRDS access, use Sharadar via Nasdaq Data Link (free tier), or redesign the factor set before Phase 1 begins.
    - **This gate must be resolved before Phase 1 starts. Phase 1 is blocked until `data_availability_gate.md` is complete.**

11. **Write `src/utils/data_loader.py`:**
    - Functions: `load_ff_factors()`, `load_equity_returns()`, `load_market_inputs()`, `load_factor_scores()`
    - Each function reads from `data/processed/` and returns a pandas DataFrame with validated schema
    - Include basic data quality checks: no NaN in key columns, date range validation, minimum row counts

12. **Run data quality report:**
    - For each dataset, log: row count, date range, missing value percentage per column, number of unique tickers (if applicable)
    - Save report to `Phase/Phase0/data_quality_report.md`

**Expected Outputs:**
- All directories created
- `requirements.txt` and working virtual environment
- `data/raw/`: FF factor CSVs, equity prices parquet, VIX CSV, macro CSV
- `data/processed/`: `factor_scores.parquet`, `market_regime_inputs.parquet`, `ff_factors.parquet`, `synthetic_ic.parquet`
- `src/utils/data_loader.py`
- `Phase/Phase0/data_quality_report.md`
- `Phase/Phase0/data_availability_gate.md`
- `Phase/Phase0/README.md` (execution log)

**Success Criteria:**
- All datasets load without errors via `data_loader.py`
- Factor scores cover at least 200 stocks per month for at least 240 months (20 years)
- No more than 5% missing values in any critical column after cleaning
- Synthetic IC dataset has known parameters that can be visually confirmed in a plot
- Data availability gate completed; at least 5 factors confirmed with acceptable construction quality

**Estimated Duration:** 4-7 days

**Dependencies:** None (first phase)

---

### Phase 1: Factor IC Time Series Construction

**Objective:** Compute rolling IC and ICIR time series for all factors, validate the computation on synthetic data, and test for IC stationarity.

**Tasks:**

1. **Write `src/factors/ic_calculator.py`:**
   - Function `compute_ic(factor_scores: pd.DataFrame, returns: pd.DataFrame, date: datetime, horizon: int = 1) -> float`: Compute Spearman rank correlation between factor scores on `date` and forward returns over `horizon` months for all stocks in the cross-section on that date.
   - Function `compute_rolling_ic(factor_scores: pd.DataFrame, returns: pd.DataFrame, factor_name: str, horizon: int = 1) -> pd.Series`: Iterate over all months, compute IC at each month, return a time series indexed by date.
   - Function `compute_rolling_icir(ic_series: pd.Series, window: int = 36) -> pd.Series`: Compute rolling ICIR = rolling_mean(IC) / rolling_std(IC) over `window` months.

2. **Validate IC calculation on synthetic data:**
   - Use the synthetic dataset from Phase 0 where factor scores are constructed to have a known rank correlation with forward returns.
   - Verify that `compute_ic` recovers the known correlation to within sampling error (95% CI should contain true value).
   - Log validation results in `Phase/Phase1/README.md`.

3. **Compute IC time series for all factors:**
   - Factors: `value_ep`, `value_bp`, `momentum_12_1`, `quality_roe`, `size_lnmcap`, `low_vol`, `short_term_rev`, `earnings_revision` (or available subset)
   - Primary horizon: 1-month forward returns
   - Rolling windows: 36 months (primary), 12 and 60 months (sensitivity)
   - Save raw IC series to `data/processed/ic_series.parquet` with columns: `date`, `factor_name`, `ic`, `horizon`, `n_stocks`

4. **Compute ICIR time series:**
   - 36-month rolling ICIR for each factor
   - Save to `data/processed/icir_series.parquet`

5. **Run ADF stationarity tests (Hypothesis H1):**
   - For each factor's IC time series, run the Augmented Dickey-Fuller test
   - Report: ADF statistic, p-value, number of lags used, critical values (1%, 5%, 10%)
   - Save results to `outputs/tables/adf_results.csv`

6. **Generate IC time series plots:**
   - One plot per factor: rolling IC with 36-month rolling mean overlaid, plus shaded +/- 1 SD band
   - One summary plot: all factors' rolling mean IC on the same axes (spaghetti plot)
   - ICIR evolution plot per factor
   - Save all plots to `outputs/figures/phase1_*.png`

7. **Compute descriptive statistics table:**
   - Per factor: mean IC, median IC, IC volatility, ICIR, max IC, min IC, skewness, kurtosis, % of months with IC > 0
   - Save to `outputs/tables/ic_descriptive_stats.csv`

8. **Sensitivity analysis on rolling window:**
   - Recompute IC with 12-month and 60-month windows
   - Report how ICIR varies across window lengths
   - Tabulate in `outputs/tables/ic_window_sensitivity.csv`

9. **Survivorship bias robustness check:**
   If a survivorship-biased universe was used in Phase 0, replicate the IC computation using the Fama-French 25 size/value portfolio returns as a bias-free proxy universe. Compare IC levels and ICIR across the two universes. Document the magnitude of survivorship bias in `Phase/Phase1/README.md`. If the FF-based IC diverges by more than 20% from the main universe IC, flag this as a material concern and note it in the Phase 6 write-up limitations section.

**Expected Outputs:**
- `src/factors/ic_calculator.py`
- `data/processed/ic_series.parquet`
- `data/processed/icir_series.parquet`
- `outputs/tables/adf_results.csv`
- `outputs/tables/ic_descriptive_stats.csv`
- `outputs/tables/ic_window_sensitivity.csv`
- `outputs/figures/phase1_ic_*.png` (one per factor + summary)
- `Phase/Phase1/README.md`

**Success Criteria:**
- Synthetic data validation passes: recovered IC within 95% CI of true value
- IC series computed for at least 5 factors over at least 200 monthly observations
- ADF test results logged with p-values for each factor
- At least 2 factors show evidence of non-stationarity (p > 0.05 for ADF) — if none do, revisit universe or factor construction
- All plots render correctly and tell a visually coherent story
- Survivorship bias robustness check (Task 9) completed and documented in `Phase/Phase1/README.md`. If FF-based IC diverges from main universe IC by more than 20%, this divergence is flagged in `Phase/Phase1/README.md` and noted as a limitation in the Phase 6 write-up. Phase 1 is considered complete regardless of the divergence magnitude — the 20% threshold triggers documentation, not a blocking escalation.

**Estimated Duration:** 5-8 days

**Dependencies:** Phase 0 complete, including data availability gate resolved

---

### Phase 2: Regime Identification (HMM / Changepoint Detection)

**Objective:** Identify market regimes using HMM on market-level features and detect structural breaks in individual factor IC time series using changepoint detection.

**Tasks:**

1. **Write `src/regime/hmm_model.py`:**
   - Function `fit_hmm(features: pd.DataFrame, n_states: int = 2, n_restarts: int = 20, max_iter: int = 200) -> hmmlearn.GaussianHMM`: Fit Gaussian HMM with full covariance, multiple random restarts, return best model by log-likelihood.
   - Function `predict_regimes(model: GaussianHMM, features: pd.DataFrame) -> pd.DataFrame`: Return DataFrame with columns `date`, `regime_label`, `regime_prob_0`, `regime_prob_1`, ...
   - Function `label_regimes(model: GaussianHMM, features: pd.DataFrame) -> dict`: Map state indices to interpretable labels ("risk-on", "risk-off") based on mean market return in each state.

2. **Write `src/regime/changepoint.py`:**
   - Function `detect_changepoints(series: pd.Series, penalty: str = "bic", min_size: int = 12, cost: str = "rbf") -> List[int]`: Run PELT algorithm, return list of changepoint indices.
   - Function `detect_changepoints_bocpd(series: pd.Series, hazard_lambda: float = 1/250) -> pd.DataFrame`: Run Bayesian Online Changepoint Detection, return run-length posterior.

3. **Fit HMM on market regime inputs (in-sample: 2000-2017):**
   - Standardize features using in-sample mean/std only
   - Fit $K = 2$ (primary), $K = 3$, $K = 4$
   - Select best $K$ by BIC
   - Report: transition matrix, state means, state covariances, state occupancy fractions, average state durations
   - Save model object via `pickle` to `Phase/Phase2/hmm_model_k2.pkl`
   - Save regime labels to `data/processed/regime_labels.parquet` with columns: `date`, `regime`, `regime_prob_risk_on`, `regime_prob_risk_off`

4. **Validate HMM labels against known events:**
   - Check that "risk-off" state coincides with: dot-com bust (2001-2002), GFC (2008-2009), COVID crash (2020-03)
   - Report overlap percentage with NBER recession dates
   - Save validation to `Phase/Phase2/hmm_validation.md`

5. **Out-of-sample regime prediction (2018-2025):**
   - Apply in-sample HMM to out-of-sample features (standardized using in-sample parameters)
   - Compare with walk-forward retrained HMM (retrain every 12 months)
   - Report: regime label agreement between static and walk-forward models

6. **Run PELT changepoint detection on each factor's IC series:**
   - Use `ruptures.Pelt(model="rbf", min_size=12).fit_predict(ic_values, pen=penalty)`
   - Compute BIC-calibrated penalty: `pen = np.log(len(ic)) * np.var(ic)`
   - Report: number of changepoints, their locations (dates), segment-wise mean IC
   - Save to `outputs/tables/changepoints_per_factor.csv`

7. **Sensitivity analysis on changepoint detection:**
   - Vary penalty multiplier: {0.5, 1.0, 1.5, 2.0} x BIC penalty
   - Vary cost function: "rbf", "l2", "normal"
   - Tabulate: how many changepoints detected per configuration
   - Save to `outputs/tables/changepoint_sensitivity.csv`

8. **Run BOCPD as robustness check (optional but recommended):**
   - Implement or use existing BOCPD on 2-3 factors
   - Compare changepoint locations with PELT
   - Report agreement/disagreement

9. **Generate regime and changepoint visualizations:**
   - Plot: market features with HMM regime shading (risk-on = green, risk-off = red)
   - Plot: each factor's IC time series with PELT changepoint vertical lines and segment means
   - Plot: HMM state posterior probabilities over time
   - Save to `outputs/figures/phase2_*.png`

10. **Validate on synthetic data:**
    - Apply HMM and PELT to synthetic IC series with known regime switches
    - Report: regime recovery accuracy, changepoint location error (in months)

**Expected Outputs:**
- `src/regime/hmm_model.py`
- `src/regime/changepoint.py`
- `Phase/Phase2/hmm_model_k2.pkl` (and k3, k4)
- `data/processed/regime_labels.parquet`
- `outputs/tables/changepoints_per_factor.csv`
- `outputs/tables/changepoint_sensitivity.csv`
- `outputs/tables/hmm_model_selection.csv` (BIC comparison for K=2,3,4)
- `outputs/figures/phase2_regime_*.png`, `outputs/figures/phase2_changepoint_*.png`
- `Phase/Phase2/hmm_validation.md`
- `Phase/Phase2/README.md`

**Success Criteria:**
- HMM successfully identifies at least 2 distinct regimes with intuitive economic interpretation
- Risk-off regime overlaps with at least 70% of NBER recession months
- PELT detects at least 1 changepoint in at least 3 out of 5+ factors
- Synthetic data validation: regime labels recovered with >80% accuracy; changepoints located within 6 months of true location
- BIC-selected model is $K = 2$ or $K = 3$ (if $K = 4$ is selected, verify state interpretability)

**Estimated Duration:** 6-9 days

**Dependencies:** Phase 0, Phase 1 complete

---

### Phase 3: Regime-Conditional Decay Analysis

**Objective:** Fit IC decay curves within each regime and test whether decay rates differ significantly across regimes (Hypothesis H3).

**Tasks:**

1. **Write `src/decay/decay_model.py`:**
   - Function `fit_exponential_decay(ic_series: pd.Series, initial_guess: tuple = (0.05, 0.02, 0.01)) -> dict`: Fit $\text{IC}(t) = A \cdot e^{-\lambda t} + c$ via `scipy.optimize.curve_fit`. Return dict with keys: `A`, `lambda`, `c`, `half_life`, `r_squared`, `aic`, `bic`, `residuals`, `popt`, `pcov`.
   - Function `fit_linear_decay(ic_series: pd.Series) -> dict`: Fit $\text{IC}(t) = A - \beta t + c$ via OLS.
   - Function `fit_constant_model(ic_series: pd.Series) -> dict`: Fit $\text{IC}(t) = \mu$.
   - Function `compare_models(ic_series: pd.Series) -> pd.DataFrame`: Fit all three models, compute AIC/BIC, run likelihood ratio test (exponential vs. constant), return comparison table.
   - Function `bootstrap_half_life(ic_series: pd.Series, n_bootstrap: int = 1000, block_length: int = 6) -> dict`: Block bootstrap on the IC series, refit exponential decay each iteration, return mean, median, and 95% CI for $\hat{t}_{1/2}$.

2. **Identify post-peak IC segments for each factor:**
   - Use 12-month rolling mean IC to find the peak date for each factor
   - Extract post-peak IC series (from peak to end of sample)
   - If a factor has no clear peak (monotonically declining from start), use the full sample
   - Log decisions in `Phase/Phase3/README.md`

3. **Fit unconditional (full-sample) decay models:**
   - For each factor, fit exponential, linear, and constant models on the post-peak IC series
   - Run likelihood ratio test: exponential vs. constant (Hypothesis H2)
   - Report: $\hat{A}$, $\hat{\lambda}$, $\hat{c}$, $\hat{t}_{1/2}$, $R^2$, AIC, BIC, LR statistic, p-value
   - Save to `outputs/tables/unconditional_decay_fits.csv`

4. **Fit regime-conditional decay models:**
   - Split each factor's post-peak IC series by regime label (from Phase 2)
   - Fit exponential decay separately within each regime
   - If a regime segment is too short (<24 months total), flag it and use linear decay instead
   - Report: $\hat{\lambda}_{\text{regime}_k}$ and $\hat{t}_{1/2, \text{regime}_k}$ for each regime and factor
   - Save to `outputs/tables/regime_conditional_decay_fits.csv`

5. **Short-window IC for regime-conditional analysis:**
   In addition to the primary 36-month rolling IC, recompute IC using a **12-month rolling window** specifically for the regime-conditional decay analysis in Phase 3. Rationale: risk-off regimes (e.g., GFC at 18 months, COVID crash at 4 months) are shorter than 36 months, so a 36-month window smears adjacent regime information into each regime's IC estimate.
   - Fit exponential decay models using both 12-month and 36-month window IC series within each regime.
   - Report: regime-specific half-life estimates under both window specifications.
   - If estimates differ materially (>30% difference in half-life), use the 12-month window as the primary specification for Phase 3 and demote 36-month to sensitivity.
   - Save comparison to `outputs/tables/regime_ic_window_comparison.csv`.

6. **Test Hypothesis H3: Regime-dependent decay rates:**
   - For $K = 2$ regimes: Welch's t-test on $\hat{\lambda}_{\text{risk-on}}$ vs. $\hat{\lambda}_{\text{risk-off}}$ across factors
   - Pool bootstrap samples of $\hat{\lambda}$ from each regime to construct test statistic distribution
   - Report: t-statistic, p-value (raw and BHY-adjusted), Cohen's d
   - For $K = 3$: one-way ANOVA + Games-Howell post-hoc
   - Save to `outputs/tables/regime_decay_test_results.csv`

7. **Compute bootstrap confidence intervals on half-lives:**
   - For each (factor, regime) pair, run block bootstrap (1000 iterations, block length 6 months)
   - Report: median half-life with 95% CI
   - Save to `outputs/tables/half_life_bootstrap_ci.csv`

8. **Generate decay analysis visualizations:**
   - Per factor: IC time series with fitted exponential decay curve overlaid (unconditional)
   - Per factor: regime-colored scatter of IC with separate decay curves per regime
   - Summary bar chart: half-life by factor and regime (with error bars from bootstrap)
   - Save to `outputs/figures/phase3_*.png`

9. **Validate on synthetic data:**
   - Apply the full pipeline to the synthetic IC series with known regime-specific decay rates
   - Verify recovery of $\lambda_{\text{regime}_1} = 0.01$ and $\lambda_{\text{regime}_2} = 0.05$ within bootstrap CI
   - Report in `Phase/Phase3/README.md`

**Expected Outputs:**
- `src/decay/decay_model.py`
- `outputs/tables/unconditional_decay_fits.csv`
- `outputs/tables/regime_conditional_decay_fits.csv`
- `outputs/tables/regime_ic_window_comparison.csv`
- `outputs/tables/regime_decay_test_results.csv`
- `outputs/tables/half_life_bootstrap_ci.csv`
- `outputs/figures/phase3_decay_*.png`
- `Phase/Phase3/README.md`

**Success Criteria:**
- Exponential decay model is a statistically better fit than constant model (LR test p < 0.05) for at least 3 factors (Hypothesis H2)
- Regime-conditional analysis is completed for all factors with sufficient data in each regime
- Hypothesis H3 test is conducted; result reported regardless of significance direction
- Bootstrap CIs computed and half-life estimates are stable (CI width < 2x point estimate)
- Synthetic data recovery: estimated $\lambda$ values within bootstrap 95% CI of true values

**Estimated Duration:** 6-9 days

**Dependencies:** Phase 1, Phase 2 complete

---

### Phase 4: Crowding Proxy Construction & Leading Indicator Test

**Objective:** Construct crowding proxies for each factor and test whether they Granger-cause IC deterioration (Hypothesis H4).

**Tasks:**

0. **MVP checkpoint:**
   Before building all 5 crowding proxies, implement and validate only the two highest-priority proxies first: `factor_return_skewness` and `pairwise_return_correlation` (both are always computable from available data). Run the Granger causality tests on these two proxies as an MVP. Only proceed to the remaining proxies (valuation spread, short interest, ETF flows) once the MVP pipeline is confirmed working end-to-end.

1. **Write `src/factors/crowding_proxies.py`:**
   - Function `compute_factor_return_skewness(factor_returns: pd.Series, window: int = 12) -> pd.Series`: Rolling skewness of factor long-short portfolio returns.
   - Function `compute_pairwise_correlation(prices: pd.DataFrame, top_quintile_tickers: List[str], window: int = 60) -> pd.Series`: Average pairwise rolling correlation among top-quintile factor stocks.
   - Function `compute_valuation_spread(factor_scores: pd.DataFrame, valuations: pd.DataFrame, factor_name: str) -> pd.Series`: Ratio of median P/E of top quintile to bottom quintile, standardized against expanding historical distribution.
   - Function `compute_short_interest_spread(short_interest: pd.DataFrame, factor_scores: pd.DataFrame, factor_name: str) -> pd.Series`: Difference in average short interest ratio between bottom and top quintile of factor.
   - Function `compute_factor_flow_proxy(etf_aum: pd.DataFrame, factor_name: str) -> pd.Series`: Monthly change in AUM of factor-tracking ETFs.

2. **Construct factor long-short portfolio returns:**
   - For each factor, each month: go long top quintile, short bottom quintile (equal-weighted)
   - Compute monthly returns for the long-short portfolio
   - Save to `data/processed/factor_ls_returns.parquet`

3. **Compute all feasible crowding proxies:**
   - Factor return skewness: computable from factor_ls_returns (always available)
   - Pairwise correlation: computable from equity prices (always available)
   - Valuation spread: requires fundamental data (computable if WRDS available; otherwise skip)
   - Short interest: use OpenBB or WRDS (if unavailable, skip)
   - Factor flow: use yfinance for ETF AUM (limited history; available from ~2013)
   - Save all proxies to `data/processed/crowding_proxies.parquet`

4. **Standardize crowding proxies:**
   - Z-score each proxy using expanding window (mean and std computed from data up to each date)
   - Verify no lookahead: proxy value at date $t$ uses only information from $\leq t$

5. **Visualize crowding proxies vs. IC:**
   - For each (factor, proxy) pair: dual-axis time series plot with IC (left) and proxy (right)
   - Highlight periods where proxy exceeds +2 SD (extreme crowding)
   - Save to `outputs/figures/phase4_crowding_*.png`

6. **Run Granger causality tests (Hypothesis H4):**
   - For each (factor, proxy) pair:
     - Run `grangercausalitytests(data[[delta_ic, proxy]], maxlag=6)`
     - Report: F-statistic and p-value for each lag 1-6
     - Select optimal lag by BIC
   - Apply BHY correction across all (factor, proxy, lag) tests
   - Save to `outputs/tables/granger_causality_results.csv`

7. **Cross-correlation analysis:**
   - Compute cross-correlation function (CCF) between each proxy and IC changes at lags -12 to +12
   - Identify peak cross-correlation lag
   - Save to `outputs/tables/cross_correlation_results.csv`

8. **Predictive regression (robustness):**
   - Run: $\Delta\text{IC}_{t+h} = \alpha + \beta \cdot \text{Proxy}_t + \gamma \cdot \text{IC}_t + \epsilon_{t+h}$ for $h \in \{1, 3, 6\}$
   - Use Newey-West standard errors (lag = $h$) to account for overlapping return horizons
   - Report: $\hat{\beta}$, t-statistic, p-value, $R^2$
   - Save to `outputs/tables/predictive_regression_results.csv`

9. **Summary table of leading indicator evidence:**
   - For each factor: which proxies (if any) are significant leading indicators, at what lag, with what effect size
   - Save to `outputs/tables/leading_indicator_summary.csv`

**Expected Outputs:**
- `src/factors/crowding_proxies.py`
- `data/processed/factor_ls_returns.parquet`
- `data/processed/crowding_proxies.parquet`
- `outputs/tables/granger_causality_results.csv`
- `outputs/tables/cross_correlation_results.csv`
- `outputs/tables/predictive_regression_results.csv`
- `outputs/tables/leading_indicator_summary.csv`
- `outputs/figures/phase4_crowding_*.png`
- `Phase/Phase4/README.md`

**Success Criteria:**
- At least 2 crowding proxies successfully computed for each factor
- Granger causality tests run for all (factor, proxy) pairs with proper BHY correction
- At least 1 proxy shows significant Granger causality (BHY-adjusted p < 0.05) for at least 1 factor — if none, document the null result and discuss implications
- No lookahead bias in proxy construction (verified by construction method)
- Cross-correlation peaks align with Granger causality results directionally

**Estimated Duration:** 7-10 days

**Dependencies:** Phase 0, Phase 1 complete; Phase 2 helpful but not strictly required

---

### Phase 5: Integrated Model & Out-of-Sample Validation

**Objective:** Combine regime labels and crowding proxies into an integrated IC decay forecasting model and evaluate it out-of-sample against naive benchmarks (Hypothesis H5).

**Tasks:**

0. **MVP checkpoint:**
   Before the full walk-forward evaluation, run a single train/test split (train: 2000-2017, test: 2018-2025) as a pipeline validation step. Confirm that: (a) no lookahead contamination exists, (b) all features are available for the test period, (c) the integrated model produces valid forecasts. Only proceed to the full rolling walk-forward once the single-split pipeline is confirmed correct.

1. **Write `src/decay/integrated_model.py`:**
   - Function `build_feature_matrix(ic_series, regime_labels, crowding_proxies, factor_name) -> pd.DataFrame`: Merge IC series, regime indicators, and crowding proxies into a single feature matrix aligned by date. Strictly no lookahead — all features at date $t$ use only information up to $t$.
   - Function `train_forecast_model(X_train, y_train, model_type="ridge") -> sklearn model`: Train a regularized regression model to predict $\text{IC}_{t+12}$ (or $\Delta\text{IC}_{t \to t+12}$).
   - Function `walk_forward_evaluation(feature_matrix, train_end_dates, test_horizon=12) -> pd.DataFrame`: Execute full walk-forward out-of-sample evaluation loop.

2. **Define feature set for the integrated model:**
   - Features at time $t$:
     - Current IC level: $\text{IC}_t$
     - Trailing IC trend: $\text{IC}_t - \text{IC}_{t-12}$
     - Trailing ICIR: 36-month rolling ICIR at $t$
     - Regime indicator: $\text{Regime}_t$ (binary or one-hot for K>2)
     - Regime posterior probability: $P(\text{risk-off}_t)$
     - Crowding proxy values (all available proxies at $t$)
   - Target: $\text{IC}_{t+12}$ (IC level 12 months ahead)
   - Alternative target: $\Delta\text{IC}_{t \to t+12} = \text{IC}_{t+12} - \text{IC}_t$

3. **Implement benchmark models:**
   - Naive trailing mean: $\hat{\text{IC}}_{t+12} = \frac{1}{36}\sum_{k=0}^{35} \text{IC}_{t-k}$
   - Random walk: $\hat{\text{IC}}_{t+12} = \text{IC}_t$
   - AR(1): $\hat{\text{IC}}_{t+12} = \hat{\alpha} + \hat{\phi} \cdot \text{IC}_t$ (trained on expanding window)
   - Save benchmark forecasts alongside integrated model forecasts

4. **Run walk-forward out-of-sample evaluation:**
   - Training periods: 2000-2017, 2000-2018, ..., 2000-2024
   - Test periods: 2018, 2019, ..., 2025 (each 12 months)
   - At each step:
     - Retrain HMM on expanding training window
     - Recompute crowding proxy z-scores on expanding window
     - Train integrated model on training data
     - Generate 12-month-ahead IC forecasts
     - Record: predicted IC, realized IC, regime label, all features
   - Save full forecast results to `outputs/tables/oos_forecast_results.csv`

5. **Compute evaluation metrics:**
   - Per model: RMSE, MAE, directional accuracy (% of months where sign of IC change correctly predicted)
   - Diebold-Mariano test: integrated model vs. each benchmark
   - Report: DM statistic, p-value, RMSE ratio
   - Save to `outputs/tables/oos_evaluation_metrics.csv`

6. **Economic significance evaluation (with transaction cost adjustment):**
   Construct a factor timing strategy as follows:
   - Each month, rank factors by predicted IC level (from integrated model).
   - Allocate to top-3 factors (equal weight), reduce/avoid bottom-3.
   - **Apply a transaction cost assumption of 5 bps per unit of factor weight turnover per month** (conservative estimate for liquid factor long-short portfolios). Deduct from monthly returns.
   - **Compute pairwise correlation among the selected top-3 factors each month.** If average pairwise correlation exceeds 0.7, flag the month as a "high-concentration" period and report separately.
   - Report both gross and net-of-cost Sharpe ratios, annualized return, max drawdown, and average monthly turnover.
   - Compare against: (a) equal-weight all factors (no timing, no cost), (b) trailing-IC timing with same cost assumption.
   - Save to `outputs/tables/factor_timing_performance.csv` with columns: `month`, `strategy`, `gross_return`, `net_return`, `turnover`, `avg_factor_correlation`, `high_concentration_flag`.

7. **Feature importance analysis:**
   - For the integrated model: report coefficients or feature importances
   - Permutation importance (shuffle each feature, measure RMSE increase)
   - Determine whether regime labels or crowding proxies contribute more to forecast accuracy
   - Save to `outputs/tables/feature_importance.csv`

8. **Generate out-of-sample visualizations:**
   - Predicted vs. realized IC scatter plot (with 45-degree line)
   - Time series: predicted IC (with uncertainty band) vs. realized IC, with regime shading
   - Cumulative return of factor timing strategy vs. benchmarks
   - Feature importance bar chart
   - Save to `outputs/figures/phase5_*.png`

9. **Validate on synthetic data:**
   - Apply the full pipeline to synthetic data with known parameters
   - Verify that the integrated model outperforms naive benchmarks when the data-generating process includes regime-dependent decay and crowding effects

**Expected Outputs:**
- `src/decay/integrated_model.py`
- `outputs/tables/oos_forecast_results.csv`
- `outputs/tables/oos_evaluation_metrics.csv`
- `outputs/tables/factor_timing_performance.csv`
- `outputs/tables/feature_importance.csv`
- `outputs/figures/phase5_oos_*.png`, `outputs/figures/phase5_timing_*.png`
- `Phase/Phase5/README.md`

**Success Criteria:**
- Walk-forward evaluation completed for all 7-8 test years without lookahead contamination
- Diebold-Mariano test conducted for integrated model vs. all benchmarks; results reported regardless of significance
- If integrated model outperforms: RMSE improvement > 5% over best benchmark and DM p < 0.10
- If integrated model does NOT outperform: document which components (regime, crowding) individually improve forecast and discuss why the combination may not help
- Factor timing strategy results reported with both gross and net-of-cost Sharpe ratios and max drawdown. If net Sharpe ratio is negative, document and discuss — this is a valid and informative result
- Feature importance analysis identifies whether regimes or crowding proxies are the primary forecast driver

**Estimated Duration:** 10-14 days

**Dependencies:** Phase 1, Phase 2, Phase 3, Phase 4 complete

---

### Phase 6: Write-up & Proposal Finalization

**Objective:** Synthesize all findings into a polished research document suitable for a quantitative research proposal or journal submission.

**Tasks:**

1. **Write executive summary (1 page):**
   - State research question, key findings, and practical implications
   - Include headline statistics: number of factors analyzed, best-fit decay half-lives, regime effect size, predictive model performance

2. **Write Introduction section:**
   - Motivate the problem: why factor decay matters for allocators and PMs
   - Literature review: cite key references on factor crowding (Lou & Polk 2021), factor timing (Arnott et al. 2019), regime-switching models in finance (Ang & Bekaert 2002), HMM applications (Bulla et al. 2011)
   - State contributions: (1) systematic IC lifecycle framework, (2) regime-conditional decay estimation, (3) crowding-based leading indicators

3. **Write Data & Methodology section:**
   - Summarize data sources, sample period, universe construction
   - Describe IC computation, decay curve fitting, HMM specification, changepoint detection, crowding proxies, statistical testing framework
   - Reference all methodological choices from Section 4 of this plan

4. **Write Results section:**
   - Subsection 1: IC lifecycle patterns (descriptive stats, ADF tests, changepoint results)
   - Subsection 2: Regime identification (HMM states, validation against macro events)
   - Subsection 3: Regime-conditional decay (half-lives by regime, H3 test results)
   - Subsection 4: Crowding as leading indicator (Granger causality, H4 results)
   - Subsection 5: Integrated out-of-sample forecast (H5, DM test, timing strategy)

5. **Write Discussion section:**
   - Interpret findings in economic context
   - Compare with prior literature
   - Discuss limitations: sample period, universe, data availability, model simplicity
   - Discuss practical applications: factor rotation, dynamic allocation, risk management

6. **Write Conclusion section:**
   - Summarize main findings (one sentence per hypothesis)
   - State whether the evidence supports the research questions
   - **Future work and productionization path:** Describe how this framework can be extended into a real-time factor decay monitoring system:
     - BOCPD runs incrementally each month as new IC data arrives, flagging factors entering potential decay.
     - Crowding proxies are refreshed monthly with new data.
     - Output: a monthly dashboard showing each factor's estimated position on its lifecycle curve, current regime, crowding level, and predicted IC 3-12 months ahead.
     - This directly addresses a PM's operational need: *"Which of my current factor allocations are at risk of decaying in the next quarter?"*
     - Frame this as the natural productionization of the research, not just a theoretical extension.

7. **Compile all figures and tables:**
   - Select the 10-15 most informative figures from Phases 1-5
   - Create a unified figure numbering scheme
   - Ensure all figures have proper titles, axis labels, legends, and captions
   - Save final publication-quality figures to `outputs/figures/final_*.png`

8. **Create appendix:**
   - Full parameter tables for all models
   - Sensitivity analysis results
   - Robustness checks (alternative window lengths, alternative decay models, BOCPD results)
   - Code availability statement

9. **Compile final document:**
   - Assemble all sections into `Phase/Phase6/research_report.md`
   - Target length: 25-35 pages (including figures and tables)
   - Proofread for consistency, statistical rigor, and clarity

10. **Create presentation slides outline:**
    - 15-20 slide structure for a 30-minute research presentation
    - Save outline to `Phase/Phase6/presentation_outline.md`

11. **Write `productionization_roadmap.md`:**
    - 1-2 page outline of a real-time factor decay monitoring system architecture
    - Describe how BOCPD, crowding proxies, and regime detection can run incrementally each month
    - Output: monthly dashboard concept showing each factor's lifecycle position, current regime, crowding level, and predicted IC
    - Save to `Phase/Phase6/productionization_roadmap.md`

**Expected Outputs:**
- `Phase/Phase6/research_report.md` (full write-up)
- `Phase/Phase6/presentation_outline.md`
- `Phase/Phase6/productionization_roadmap.md` (1-2 page outline of real-time monitoring system architecture)
- `outputs/figures/final_*.png` (publication-quality figures)
- `Phase/Phase6/README.md`

**Success Criteria:**
- Research report is self-contained: a reader with quantitative finance background can understand the full methodology and reproduce results
- All statistical claims include test name, test statistic, p-value, and effect size
- All figures have proper labels and captions
- Methodology section is detailed enough to serve as a replication guide
- Discussion honestly addresses limitations and null results (if any)

**Estimated Duration:** 5-8 days

**Dependencies:** All prior phases complete

---

## 6. File Structure

```
project-root/
├── plan.md                          # This document
├── CHECKLISTS.md                    # Task-level progress tracking
├── requirements.txt                 # Python dependencies
├── .venv/                           # Virtual environment (not committed)
├── data/
│   ├── raw/                         # Unprocessed downloaded data
│   │   ├── ff5_monthly.csv
│   │   ├── ff_momentum_monthly.csv
│   │   ├── equity_prices.parquet
│   │   ├── vix_daily.csv
│   │   └── macro_daily.csv
│   └── processed/                   # Cleaned, merged, analysis-ready data
│       ├── factor_scores.parquet
│       ├── market_regime_inputs.parquet
│       ├── ff_factors.parquet
│       ├── synthetic_ic.parquet
│       ├── ic_series.parquet
│       ├── icir_series.parquet
│       ├── regime_labels.parquet
│       ├── factor_ls_returns.parquet
│       └── crowding_proxies.parquet
├── Phase/
│   ├── Phase0/
│   │   ├── README.md                # Execution log
│   │   ├── data_quality_report.md
│   │   └── data_availability_gate.md
│   ├── Phase1/
│   │   └── README.md
│   ├── Phase2/
│   │   ├── README.md
│   │   ├── hmm_model_k2.pkl
│   │   └── hmm_validation.md
│   ├── Phase3/
│   │   └── README.md
│   ├── Phase4/
│   │   └── README.md
│   ├── Phase5/
│   │   └── README.md
│   └── Phase6/
│       ├── README.md
│       ├── research_report.md
│       ├── presentation_outline.md
│       └── productionization_roadmap.md
├── notebooks/                       # Exploratory Jupyter notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_ic_analysis.ipynb
│   ├── 03_regime_analysis.ipynb
│   ├── 04_decay_analysis.ipynb
│   └── 05_integrated_model.ipynb
├── src/
│   ├── __init__.py
│   ├── factors/
│   │   ├── __init__.py
│   │   ├── ic_calculator.py         # IC and ICIR computation
│   │   └── crowding_proxies.py      # Crowding proxy construction
│   ├── regime/
│   │   ├── __init__.py
│   │   ├── hmm_model.py             # HMM fitting and prediction
│   │   └── changepoint.py           # PELT and BOCPD changepoint detection
│   ├── decay/
│   │   ├── __init__.py
│   │   ├── decay_model.py           # Exponential decay fitting, model comparison
│   │   └── integrated_model.py      # Integrated forecasting model
│   └── utils/
│       ├── __init__.py
│       ├── data_loader.py           # Data loading utilities
│       ├── statistics.py            # BHY correction, DM test, bootstrap utilities
│       └── plotting.py              # Shared plotting helpers
└── outputs/
    ├── figures/                     # All generated plots
    │   ├── phase1_ic_*.png
    │   ├── phase2_regime_*.png
    │   ├── phase2_changepoint_*.png
    │   ├── phase3_decay_*.png
    │   ├── phase4_crowding_*.png
    │   ├── phase5_oos_*.png
    │   ├── phase5_timing_*.png
    │   └── final_*.png              # Publication-quality figures
    └── tables/                      # All generated CSV tables
        ├── adf_results.csv
        ├── ic_descriptive_stats.csv
        ├── ic_window_sensitivity.csv
        ├── changepoints_per_factor.csv
        ├── changepoint_sensitivity.csv
        ├── hmm_model_selection.csv
        ├── unconditional_decay_fits.csv
        ├── regime_conditional_decay_fits.csv
        ├── regime_decay_test_results.csv
        ├── half_life_bootstrap_ci.csv
        ├── regime_ic_window_comparison.csv
        ├── granger_causality_results.csv
        ├── cross_correlation_results.csv
        ├── predictive_regression_results.csv
        ├── leading_indicator_summary.csv
        ├── oos_forecast_results.csv
        ├── oos_evaluation_metrics.csv
        ├── factor_timing_performance.csv
        └── feature_importance.csv
```

---

## 7. Progress Tracker

### 7.1 Phase-Level Summary

| Phase | Status | Date | Key Outputs | Notes |
|-------|--------|------|-------------|-------|
| Phase 0: Environment Setup & Data Acquisition | [x] Complete | 2026-03-07 | 5 raw data files (16.9 MB), 13 processed parquets (8.5 MB), data availability gate passed | 199/200 tickers downloaded; survivorship bias documented |
| Phase 1: Factor IC Time Series Construction | [x] Complete | 2026-03-07 | ic_series, icir_series, ADF results, 9 figures, descriptive stats | 7 factors, all ADF reject unit root |
| Phase 2: Regime Identification (HMM / Changepoint) | [x] Complete | 2026-03-08 | regime_labels (K=3), 14–17 changepoints/factor, 8 figures | H1 supported; NBER recall 100% |
| Phase 3: Regime-Conditional Decay Analysis | [x] Complete | 2026-03-08 | Decay fits (unconditional + regime), bootstrap CIs, 15 figures | H2 partial; H3 not supported (p=0.651) |
| Phase 4: Crowding Proxy Construction & Leading Indicator Test | [x] Complete | 2026-03-08 | 2 crowding proxies, Granger results, CCF, 12 figures | H4 not supported (0/66 after BHY) |
| Phase 5: Integrated Model & Out-of-Sample Validation | [x] Complete | 2026-03-09 | Walk-forward forecasts, DM tests, timing strategy, 4 figures | H5 partial; Net Sharpe 0.853 |
| Phase 6: Write-up & Proposal Finalization | [x] Complete | 2026-03-09 | research_report.md, presentation_outline.md, productionization_roadmap.md, 13 final figures | ~30 pages, 16 tables, 13 figures |
| Phase 7: Testing & Quality Assurance | [x] Complete | 2026-03-10 | 115 tests (8 files), pytest infrastructure, conftest.py with 10 fixtures | 115 passed, 0 failed, ~10s runtime |

### 7.2 Task-Level Checklists

See **[`CHECKLISTS.md`](CHECKLISTS.md)** for per-task checkbox tracking within each phase. A phase is complete only when all its tasks are checked in `CHECKLISTS.md` and its success criteria (defined in Section 5) are met.

**All 8 phases completed. Project finished 2026-03-10.**

---

## 8. Key Risks & Mitigations

### 8.1 Data Availability Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| WRDS access unavailable (no CRSP/Compustat) | Medium | High — limits factor construction to FF proxies | Use Fama-French factor-mimicking portfolio returns as proxies for individual stock factor scores. Construct size, value, momentum from yfinance price data. Quality and earnings revision factors may be unavailable. Mitigation now enforced via Phase 0 data availability gate (blocking checkpoint). Do not proceed to Phase 1 without resolving factor set. |
| Short interest data unavailable or limited history | Medium | Medium — cannot construct 1 of 5 crowding proxies | Drop short interest proxy; rely on remaining 4 proxies (return skewness, pairwise correlation, valuation spread, ETF flows). |
| Survivorship bias in yfinance equity universe | High | Medium — biases IC estimates upward | Primary mitigation: obtain point-in-time constituent lists via Sharadar (Nasdaq Data Link, free tier) or Tiingo (free tier). If unavailable, use current S&P 500 constituents but document as known bias source and run dedicated survivorship bias robustness check in Phase 1 (Task 9) using FF 25 size/value portfolios (survivorship-bias-free by construction). |
| Insufficient time range for ETF AUM data | High | Low — affects only flow proxy | Factor ETFs (VLUE, MTUM, etc.) launched ~2013. Limit flow proxy to 2013-2025. Other proxies cover full sample. |

### 8.2 Lookahead Bias Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Using future data in factor score construction | Medium | Critical — invalidates all results | Strictly use point-in-time data. Factor scores at month $t$ use only data reported by date $t$. For accounting data, apply a 3-month reporting lag (e.g., Q4 earnings available in March). |
| Regime labels use future information | Medium | Critical — inflates out-of-sample performance | HMM trained on expanding window only up to $T_{\text{train}}$. Regime labels for test period are predictions, not in-sample fits. Walk-forward retraining ensures no future data leakage. |
| Crowding proxy z-scores use future distribution | Low | Medium — biases proxy magnitudes | Use expanding-window standardization: mean and std at time $t$ computed from all data up to $t$, never beyond. |
| IC computation uses contemporaneous or future returns | Low | Critical | Carefully verify that IC at month $t$ uses factor scores at $t$ and returns from $t$ to $t+h$ (forward returns, not contemporaneous). Unit test this with known data. |

### 8.3 Multiple Testing / Data Snooping Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Testing many (factor, proxy, lag) combinations inflates false positives | High | High — spurious "significant" results | Apply BHY procedure at FDR = 0.05 across all tests within each hypothesis. Report both raw and adjusted p-values. Count total number of tests performed. |
| Cherry-picking the "best" decay model per factor | Medium | Medium — overstated model fit | Pre-register model comparison: always fit all three models (exponential, linear, constant) and report all. Selection by AIC/BIC, not by "which looks best." |
| Factor selection bias (choosing factors that show decay) | Medium | Medium — biased lifecycle conclusions | Pre-specify the factor list (Section 4.1) before examining any IC series. Do not add or remove factors based on preliminary results. |

### 8.4 Model Overfitting Risks

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| HMM overfits to in-sample noise with too many states | Medium | Medium — unstable regime labels | Select $K$ by BIC. Require each state to have $\geq 5\%$ occupancy. Validate against known macro events. Walk-forward retraining tests out-of-sample label stability. |
| Integrated forecast model overfits with too many features | Medium | High — poor out-of-sample performance | Use Ridge regression (L2 regularization). Cross-validate regularization parameter within training set. Limit to $\leq 10$ features. Report feature importance to identify redundant predictors. |
| Decay curve fitting overfits noise in short IC segments | Medium | Medium — unreliable half-life estimates | Require minimum 24 months of data for exponential decay fit. Use block bootstrap to quantify estimation uncertainty. Report confidence intervals alongside point estimates. |

### 8.5 Regime Label Instability

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| HMM labels are sensitive to initialization | Medium | Medium — non-reproducible results | Run 20 random restarts per fit, select by log-likelihood. Fix random seed for reproducibility. Report label stability across restarts (fraction of months with same label across top-5 models). |
| HMM labels shift when retraining with more data | High | High — regime-conditional decay estimates are non-comparable across walk-forward steps | Track label concordance between consecutive retraining steps. If concordance drops below 80%, flag instability. Consider using BOCPD as an alternative that doesn't require retraining. |
| Regime labels are ambiguous (states not economically interpretable) | Medium | Medium — weakens narrative | For each state, report: mean return, mean VIX, mean credit spread, duration distribution. If states are not interpretable, consider alternative feature sets or reduce to $K = 2$. |

---

## 9. Pipeline Execution Order

### 9.1 Dependency DAG

```
                        ┌─────────────────────┐
                        │  Raw Data Download   │
                        │  (FF, yfinance,      │
                        │   FRED, Sharadar)    │
                        └─────────┬────────────┘
                                  │
                        ┌─────────▼────────────┐
                        │  data_loader.py       │
                        │  → processed parquets │
                        └─────────┬────────────┘
                                  │
                    ┌─────────────┼─────────────┐
                    │             │             │
          ┌─────────▼──────┐     │    ┌────────▼─────────┐
          │ ic_calculator.py│     │    │  hmm_model.py    │
          │ → ic_series     │     │    │  → regime_labels │
          │ → icir_series   │     │    │                  │
          └────────┬───────┘     │    │  changepoint.py  │
                   │             │    │  → changepoints  │
                   │             │    └────────┬─────────┘
                   │             │             │
                   ├─────────────┤             │
                   │             │             │
          ┌────────▼───────┐    │    ┌────────▼─────────┐
          │crowding_proxies│    │    │  decay_model.py   │
          │.py             │    │    │  → decay fits     │
          │→ crowding_     │    │    │  → half-lives     │
          │  proxies       │    │    │  (uses regimes +  │
          │→ factor_ls_    │    │    │   IC series)      │
          │  returns       │    │    └────────┬─────────┘
          └────────┬───────┘             │
                   │                     │
                   ├─────────────────────┤
                   │                     │
          ┌────────▼─────────────────────▼──┐
          │      integrated_model.py         │
          │  (IC + regimes + crowding)       │
          │  → oos_forecast_results          │
          │  → factor_timing_performance     │
          └─────────────────────────────────┘
```

### 9.2 Script Execution Sequence

Each step lists: the script/action, its inputs, its outputs, and the CLI command. Steps at the same level with the same `→` depth can be run in parallel.

#### Stage A: Data Acquisition (Phase 0, Tasks 1-9)

| Step | Script / Action | Inputs | Outputs | CLI Command |
|------|----------------|--------|---------|-------------|
| A1 | Create directory structure | — | All project dirs | `python -c "from pathlib import Path; [Path(d).mkdir(parents=True, exist_ok=True) for d in ['data/raw','data/processed','Phase/Phase0','Phase/Phase1','Phase/Phase2','Phase/Phase3','Phase/Phase4','Phase/Phase5','Phase/Phase6','notebooks','src/factors','src/regime','src/decay','src/utils','outputs/figures','outputs/tables']]"` |
| A2 | Install dependencies | `requirements.txt` | `.venv/` | `python3.10 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt` |
| A3 | Download FF factors | — | `data/raw/ff5_monthly.csv`, `data/raw/ff_momentum_monthly.csv` | `python -m src.utils.data_loader --download-ff` |
| A4 | Download equity prices | S&P 500 constituent list | `data/raw/equity_prices.parquet` | `python -m src.utils.data_loader --download-equity` |
| A5 | Download VIX + macro | — | `data/raw/vix_daily.csv`, `data/raw/macro_daily.csv` | `python -m src.utils.data_loader --download-macro` |
| A6 | Construct factor scores | `data/raw/equity_prices.parquet`, `data/raw/ff5_monthly.csv` | `data/processed/factor_scores.parquet` | `python -m src.factors.ic_calculator --build-scores` |
| A7 | Build market regime inputs | `data/raw/vix_daily.csv`, `data/raw/macro_daily.csv` | `data/processed/market_regime_inputs.parquet` | `python -m src.utils.data_loader --build-regime-inputs` |
| A8 | Generate synthetic dataset | — | `data/processed/synthetic_ic.parquet` | `python -m src.utils.data_loader --generate-synthetic` |
| A9 | **Data availability gate** | All raw + processed data | `Phase/Phase0/data_availability_gate.md` | Manual audit — **BLOCKING** |

#### Stage B: IC Construction (Phase 1)

| Step | Script / Action | Inputs | Outputs | CLI Command |
|------|----------------|--------|---------|-------------|
| B1 | Compute IC series | `data/processed/factor_scores.parquet`, `data/raw/equity_prices.parquet` | `data/processed/ic_series.parquet` | `python -m src.factors.ic_calculator --compute-ic` |
| B2 | Compute ICIR series | `data/processed/ic_series.parquet` | `data/processed/icir_series.parquet` | `python -m src.factors.ic_calculator --compute-icir` |
| B3 | ADF stationarity tests | `data/processed/ic_series.parquet` | `outputs/tables/adf_results.csv` | `python -m src.factors.ic_calculator --adf-test` |
| B4 | IC descriptive stats + plots | `data/processed/ic_series.parquet` | `outputs/tables/ic_descriptive_stats.csv`, `outputs/figures/phase1_*.png` | `python -m src.factors.ic_calculator --describe` |
| B5 | Survivorship bias check | `data/processed/ic_series.parquet`, FF 25 portfolios | Documented in `Phase/Phase1/README.md` | `python -m src.factors.ic_calculator --survivorship-check` |

#### Stage C: Regime Identification (Phase 2) — can start after B1

| Step | Script / Action | Inputs | Outputs | CLI Command |
|------|----------------|--------|---------|-------------|
| C1 | Fit HMM | `data/processed/market_regime_inputs.parquet` | `Phase/Phase2/hmm_model_k2.pkl`, `data/processed/regime_labels.parquet` | `python -m src.regime.hmm_model --fit` |
| C2 | Validate HMM vs. NBER dates | `data/processed/regime_labels.parquet` | `Phase/Phase2/hmm_validation.md` | `python -m src.regime.hmm_model --validate` |
| C3 | PELT changepoint detection | `data/processed/ic_series.parquet` | `outputs/tables/changepoints_per_factor.csv` | `python -m src.regime.changepoint --pelt` |
| C4 | Changepoint sensitivity | `data/processed/ic_series.parquet` | `outputs/tables/changepoint_sensitivity.csv` | `python -m src.regime.changepoint --sensitivity` |

#### Stage D: Decay Analysis (Phase 3) — requires B1, B2, C1, C3

| Step | Script / Action | Inputs | Outputs | CLI Command |
|------|----------------|--------|---------|-------------|
| D1 | Fit unconditional decay | `data/processed/ic_series.parquet` | `outputs/tables/unconditional_decay_fits.csv` | `python -m src.decay.decay_model --fit-unconditional` |
| D2 | Fit regime-conditional decay | `data/processed/ic_series.parquet`, `data/processed/regime_labels.parquet` | `outputs/tables/regime_conditional_decay_fits.csv` | `python -m src.decay.decay_model --fit-regime` |
| D3 | Short-window IC comparison | `data/processed/ic_series.parquet` (12mo), `data/processed/regime_labels.parquet` | `outputs/tables/regime_ic_window_comparison.csv` | `python -m src.decay.decay_model --window-comparison` |
| D4 | H3 test + bootstrap CIs | Regime-conditional fits | `outputs/tables/regime_decay_test_results.csv`, `outputs/tables/half_life_bootstrap_ci.csv` | `python -m src.decay.decay_model --test-h3` |

#### Stage E: Crowding Proxies (Phase 4) — requires B1; can run parallel to C and D

| Step | Script / Action | Inputs | Outputs | CLI Command |
|------|----------------|--------|---------|-------------|
| E0 | **MVP: 2-proxy pipeline** | `data/processed/factor_scores.parquet`, `data/raw/equity_prices.parquet` | MVP Granger results | `python -m src.factors.crowding_proxies --mvp` |
| E1 | Build factor L/S returns | `data/processed/factor_scores.parquet`, `data/raw/equity_prices.parquet` | `data/processed/factor_ls_returns.parquet` | `python -m src.factors.crowding_proxies --build-ls` |
| E2 | Compute all crowding proxies | `data/processed/factor_ls_returns.parquet`, `data/raw/equity_prices.parquet` | `data/processed/crowding_proxies.parquet` | `python -m src.factors.crowding_proxies --compute-all` |
| E3 | Granger causality tests (H4) | `data/processed/ic_series.parquet`, `data/processed/crowding_proxies.parquet` | `outputs/tables/granger_causality_results.csv` | `python -m src.factors.crowding_proxies --granger` |
| E4 | Cross-correlation + predictive regression | Same as E3 | `outputs/tables/cross_correlation_results.csv`, `outputs/tables/predictive_regression_results.csv` | `python -m src.factors.crowding_proxies --regression` |

#### Stage F: Integrated Model (Phase 5) — requires D4, E3

| Step | Script / Action | Inputs | Outputs | CLI Command |
|------|----------------|--------|---------|-------------|
| F0 | **MVP: single split validation** | All processed data | Validation log | `python -m src.decay.integrated_model --mvp-split` |
| F1 | Walk-forward OOS evaluation | `data/processed/ic_series.parquet`, `data/processed/regime_labels.parquet`, `data/processed/crowding_proxies.parquet` | `outputs/tables/oos_forecast_results.csv` | `python -m src.decay.integrated_model --walk-forward` |
| F2 | Evaluation metrics + DM test | OOS forecasts | `outputs/tables/oos_evaluation_metrics.csv` | `python -m src.decay.integrated_model --evaluate` |
| F3 | Factor timing strategy | OOS forecasts, factor returns | `outputs/tables/factor_timing_performance.csv` | `python -m src.decay.integrated_model --timing` |
| F4 | Feature importance | Trained models | `outputs/tables/feature_importance.csv` | `python -m src.decay.integrated_model --importance` |

#### Stage G: Write-up (Phase 6) — requires all above

| Step | Script / Action | Inputs | Outputs |
|------|----------------|--------|---------|
| G1 | Compile report | All tables + figures | `Phase/Phase6/research_report.md` |
| G2 | Presentation outline | Report | `Phase/Phase6/presentation_outline.md` |
| G3 | Productionization roadmap | Research findings | `Phase/Phase6/productionization_roadmap.md` |

### 9.3 Parallelism Map

```
Time →

Phase 0 ████████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░
                        ↓ gate
Phase 1                 ██████████████░░░░░░░░░░░░░░░░░░░░░░░░░░
Phase 2                 ░░░░░░████████████████░░░░░░░░░░░░░░░░░░
                              (starts after B1)
Phase 4                 ░░░░░░░░░░████████████████░░░░░░░░░░░░░░
                                  (parallel to Phase 2/3, needs B1)
Phase 3                 ░░░░░░░░░░░░░░░░██████████░░░░░░░░░░░░░░
                                        (needs C1 + B1)
Phase 5                 ░░░░░░░░░░░░░░░░░░░░░░░░░░████████████░░
                                                  (needs D4 + E3)
Phase 6                 ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░████░
```

Key insight: **Phase 2 and Phase 4 can partially overlap** since Phase 4 only needs IC series (from Phase 1), not regime labels. Phase 3 is the true bottleneck — it requires both IC series and regime labels.

### 9.4 Artifact Verification Checklist

Use this checklist to verify that all expected intermediate files exist before starting a downstream phase. Run `ls` against each path.

```bash
# Before Phase 1 (verify Phase 0 outputs):
ls data/processed/factor_scores.parquet
ls data/processed/market_regime_inputs.parquet
ls data/processed/ff_factors.parquet
ls data/processed/synthetic_ic.parquet
ls Phase/Phase0/data_availability_gate.md
ls src/utils/data_loader.py

# Before Phase 2 (verify Phase 1 outputs):
ls data/processed/ic_series.parquet
ls data/processed/icir_series.parquet
ls outputs/tables/adf_results.csv

# Before Phase 3 (verify Phase 1 + 2 outputs):
ls data/processed/regime_labels.parquet
ls outputs/tables/changepoints_per_factor.csv
ls Phase/Phase2/hmm_model_k2.pkl

# Before Phase 4 (verify Phase 1 outputs):
ls data/processed/ic_series.parquet
ls data/processed/factor_scores.parquet

# Before Phase 5 (verify Phase 3 + 4 outputs):
ls outputs/tables/regime_conditional_decay_fits.csv
ls outputs/tables/half_life_bootstrap_ci.csv
ls data/processed/crowding_proxies.parquet
ls outputs/tables/granger_causality_results.csv

# Before Phase 6 (verify all outputs):
ls outputs/tables/oos_forecast_results.csv
ls outputs/tables/oos_evaluation_metrics.csv
ls outputs/tables/factor_timing_performance.csv
ls outputs/tables/feature_importance.csv
```

---

*Plan generated: 2026-03-06*
*Last updated: 2026-03-07*
*Estimated total project duration: 43-65 days*
