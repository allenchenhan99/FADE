# Factor Alpha Decay Estimation (FADE): Regime-Conditional IC Lifecycle Analysis and Predictive Framework

**Author:** Allen Chen
**Date:** March 2026
**Version:** 1.0

---

## Executive Summary

This study develops a systematic framework for analyzing the lifecycle of alpha factor effectiveness — measured by Information Coefficient (IC) — across market regimes. We examine seven equity factors in the S&P 500 universe over 2001–2025, testing whether (1) factor IC exhibits structural breaks and exponential decay, (2) decay rates vary across market regimes identified by a Hidden Markov Model, (3) crowding proxies serve as leading indicators of IC decline, and (4) an integrated Ridge regression model combining IC history, regime state, and crowding signals can forecast IC out-of-sample.

**Key findings:**

- **Structural breaks are pervasive.** PELT changepoint detection identifies 14–17 statistically significant structural breaks per factor's IC time series, confirming that factor effectiveness is not stationary (H1 supported).
- **Exponential decay is weak.** Only 2 of 4 price-based factors (short-term reversal, size) show statistically significant decay in post-peak IC segments, but with very low explanatory power (R² = 0.02–0.07). FF-based factor tests are invalidated by extreme residual autocorrelation (H2 partially supported).
- **Regime-dependent decay is not significant.** A Friedman test across 7 factors and 3 HMM regimes (bull, neutral, crisis) finds no evidence that decay rates differ by regime (χ² = 0.86, p = 0.651). Factors decay *slower* in crisis — opposite to the naive expectation (H3 not supported).
- **Crowding proxies are not leading indicators.** None of 66 Granger causality tests (11 factor-proxy pairs × 6 lag orders) survive Benjamini–Hochberg–Yekutieli correction. The closest signal (low-volatility × pairwise return correlation) has raw p = 0.003 but BHY-adjusted p = 0.509 (H4 not supported).
- **Integrated model provides marginal value.** In walk-forward evaluation (2018–2025), the Ridge model significantly outperforms the random walk for 4/7 factors but outperforms the trailing mean for only 1/7 (momentum, DM p = 0.041). A factor timing strategy based on the integrated model achieves a net Sharpe ratio of 0.85, versus 0.83 for simple trailing-IC timing — a modest improvement (H5 partially supported).
- **Permutation importance analysis** reveals that only 5 of 10 features have positive predictive contribution, with the top 4 (IC-based features) accounting for nearly all the signal. The current IC level alone dominates; regime posteriors and crowding proxies add negligible or negative value.

**Practical implication:** For factor timing in the S&P 500, a simple trailing-IC rule captures most of the forecastable variation. The regime-conditional and crowding-augmented framework adds complexity without proportional benefit. The strongest case for the integrated model is in momentum timing, where regime awareness provides a statistically significant edge.

---

## 1. Introduction

### 1.1 Motivation

Quantitative equity strategies rely on the persistent effectiveness of alpha factors — systematic characteristics (value, momentum, quality, etc.) that predict cross-sectional stock returns. A factor's *Information Coefficient* (IC) — the rank correlation between factor scores and subsequent returns — serves as the canonical measure of predictive power. When IC declines, the factor ceases to generate alpha, and portfolios built on it underperform.

For portfolio managers and allocators, understanding *when* and *why* factor effectiveness decays is critical. Factor decay can arise from:

1. **Crowding:** As more capital chases the same signal, price impact erodes returns (Lou & Polk, 2021; Chinco & Fos, 2020).
2. **Regime shifts:** Macroeconomic transitions (e.g., from low-rate to high-rate environments) alter the economic mechanism underlying a factor (Ang & Bekaert, 2002).
3. **Structural change:** Regulatory shifts, market microstructure evolution, or information technology advances permanently alter factor dynamics (McLean & Pontiff, 2016).

Despite the practical importance of factor decay, most academic work treats factor returns as stationary or analyzes decay in aggregate (Harvey et al., 2016). Few studies examine the *dynamics* of individual factor IC over time, condition on market regimes, or attempt to forecast future IC.

### 1.2 Literature Review

**Factor timing and decay.** Arnott et al. (2019) document that factor valuations predict long-term factor returns, suggesting factors have time-varying expected returns. Asness et al. (2017) show that value spreads forecast value factor returns. These findings imply that factor effectiveness follows a lifecycle — periods of high IC followed by decay as signals become crowded or the underlying economic mechanism shifts.

**Regime-switching models in finance.** Hidden Markov Models (HMMs) have been widely applied to financial time series. Ang & Bekaert (2002) use regime-switching models to capture time-varying equity risk premia. Hamilton (1989) introduces the foundational regime-switching framework. Bulla et al. (2011) apply HMMs to asset allocation, demonstrating that regime identification improves portfolio construction. Guidolin & Timmermann (2007) show that regime-switching models capture fat tails and time-varying correlations in asset returns.

**Factor crowding.** Lou & Polk (2021) develop crowding measures based on co-movement among crowded positions. Chinco & Fos (2020) study how similarity among active strategies predicts return reversals. The crowding literature suggests that high crowding should forecast factor IC decline, as price impact erodes the underlying signal.

**Changepoint detection.** Killick et al. (2012) introduce the PELT algorithm for efficient offline changepoint detection. Adams & MacKay (2007) develop Bayesian Online Changepoint Detection (BOCPD) for real-time monitoring. These methods have been applied to volatility regimes (Frick et al., 2014) but rarely to factor IC time series.

### 1.3 Contributions

This study makes three contributions:

1. **Systematic IC lifecycle framework.** We construct monthly IC time series for seven factors (four price-based, three Fama–French-based) over 25 years, apply changepoint detection to identify structural breaks, and test for exponential decay in post-peak segments.

2. **Regime-conditional decay estimation.** We fit a three-state HMM to macroeconomic indicators (market returns, VIX, realized volatility, credit spreads), estimate factor-specific decay rates conditional on each regime, and test whether decay rates differ significantly across regimes.

3. **Integrated forecasting model.** We combine IC history, regime indicators, and crowding proxies in a regularized regression model, evaluate out-of-sample via walk-forward testing with Diebold–Mariano tests, and assess economic significance through a factor timing strategy.

### 1.4 Research Questions and Hypotheses

| Hypothesis | Statement |
|------------|-----------|
| H1 | Factor IC time series exhibit statistically significant structural breaks |
| H2 | Post-peak IC segments follow exponential decay |
| H3 | Decay rates differ significantly across HMM-identified market regimes |
| H4 | Crowding proxies Granger-cause changes in future IC |
| H5 | An integrated model outperforms naive benchmarks in out-of-sample IC forecasting |

---

## 2. Data and Methodology

### 2.1 Data Sources and Sample

**Universe:** S&P 500 constituents (approximately 200 tickers with available price data), January 2001 – December 2025.

**Equity prices:** Daily adjusted close prices from Tiingo and Yahoo Finance, used for price-based factor construction and long-short portfolio returns.

**Fama–French factor data:** Monthly factor returns (Market, SMB, HML, RMW, CMA) plus the Momentum factor, downloaded from Kenneth French's data library.

**Macro indicators:** Monthly VIX (CBOE), 10-year and 2-year Treasury yields, BAA and AAA corporate bond yields (FRED), used for HMM regime identification.

**Sample period:** IC series span January 2001 – December 2025 (approximately 300 monthly observations per factor). Walk-forward evaluation covers 2018–2025 (8 annual test windows).

**Known limitations:**
- **Survivorship bias:** The equity universe uses current S&P 500 constituents, not historical membership. This biases price-based IC upward for factors correlated with survival (e.g., size). Robustness checks against Fama–French aggregate factors show moderate alignment (ρ = 0.37–0.77), suggesting bias is present but does not materially alter IC lifecycle patterns.
- **No fundamental data:** Without WRDS access, we cannot construct valuation-spread or short-interest crowding proxies, limiting Hypothesis 4 testing.

### 2.2 Factor Construction

Seven factors are analyzed, divided into two construction methodologies:

**Price-based factors (4):** Factor scores computed cross-sectionally from equity price data each month. IC is the Spearman rank correlation between factor scores at month *t* and forward 1-month returns.

| Factor | Score Definition | Score Direction |
|--------|-----------------|-----------------|
| momentum_12_1 | Cumulative return months t−12 to t−1 | Higher = stronger momentum |
| short_term_rev | Return month t−1 | Higher = more reversal signal |
| size_lnprice | log(price) | Higher = larger (proxy for market cap) |
| low_vol | Negative of 60-day realized volatility | Higher = lower volatility |

**FF-based factors (3):** IC is proxied by the 36-month rolling mean of the corresponding Fama–French factor return. This captures the time-varying effectiveness of value, quality, and investment factors without requiring cross-sectional stock-level data.

| Factor | FF Series Used |
|--------|---------------|
| value_hml | HML |
| quality_rmw | RMW |
| investment_cma | CMA |

**ICIR:** The Information Coefficient Information Ratio is computed as the rolling 36-month mean IC divided by its rolling standard deviation, providing a risk-adjusted measure of factor effectiveness.

### 2.3 Changepoint Detection (H1)

We apply the Pruned Exact Linear Time (PELT) algorithm (Killick et al., 2012) to each factor's IC time series. PELT identifies time points where the statistical properties of the series change, under an RBF (radial basis function) cost model with penalty parameter 1.0.

As a robustness check, we also apply Bayesian Online Changepoint Detection (BOCPD; Adams & MacKay, 2007). BOCPD is designed for real-time monitoring but provides an alternative perspective on structural stability.

**Sensitivity analysis:** We test three cost models (RBF, L2, Normal) across penalty values {0.5, 1.0, 2.0, 5.0} and report the primary specification (RBF, penalty = 1.0) alongside sensitivity results.

### 2.4 Exponential Decay Model (H2)

For each factor, we identify post-peak IC segments (periods following local IC maxima) and fit an exponential decay model:

$$IC(t) = IC_0 \cdot e^{-\lambda t} + C$$

where IC₀ is the initial IC level, λ is the decay rate, *t* is time since peak (months), and *C* is the asymptotic IC level. The half-life is ln(2)/λ.

We compare this to a constant model (IC(t) = mean) using a likelihood ratio test with Durbin–Watson diagnostic for residual autocorrelation. If DW < 1.0, we flag the LR test as potentially invalid due to violated independence assumptions.

**Boundary detection:** Fits where λ hits the optimization boundary (e.g., λ → 0 or λ → upper bound) are flagged and demoted to linear fits to avoid reporting degenerate exponential parameters.

### 2.5 Hidden Markov Model (H3)

We fit a Gaussian HMM with K = 3 states to five monthly macro features:

1. Market excess return (mkt_rf from FF)
2. VIX level
3. 60-day realized volatility of the S&P 500
4. Term spread (10Y − 2Y Treasury yield)
5. Credit spread (BAA − AAA corporate bond yield)

**Model selection:** K is chosen as the value with the lowest BIC subject to all states having ≥5% occupancy. K = 3 is selected (Bull, Neutral, Crisis).

**Regime labeling:** States are labeled by sorting on average realized volatility (lowest = Bull, highest = Crisis).

**Walk-forward protocol:** For out-of-sample evaluation (Phase 5), the HMM is retrained from scratch at each annual step on the expanding training window, avoiding lookahead bias. Regime labels can shift across steps as the training window grows.

**Validation:** HMM crisis labels are compared to NBER recession dates (recall, precision) and known market events (2008 GFC, 2020 COVID).

### 2.6 Regime-Conditional Decay (H3)

For each of the K = 3 regimes, we fit the exponential decay model separately to IC segments classified under that regime. This yields regime-specific decay rates λ_bull, λ_neutral, λ_crisis.

**Statistical test:** We test H3 (decay rates differ across regimes) using:
- Friedman test across K = 3 regimes with 7 factors as blocks
- Pairwise Wilcoxon signed-rank test (bull vs. crisis)

**Bootstrap confidence intervals:** 500 bootstrap resamples per (factor, regime) pair, resampling (y, t) pairs jointly to preserve the time-decay relationship. Report median λ and 95% percentile CI.

### 2.7 Crowding Proxies (H4)

Two crowding proxies are constructed:

1. **Factor return skewness:** Rolling 12-month skewness of factor long-short portfolio returns. Negative skewness may indicate crowding-induced left-tail risk (all 7 factors).

2. **Pairwise return correlation:** Average rolling 60-day pairwise correlation among top-quintile stocks for each price-based factor. High correlation indicates concentration risk and potential crowding (4 price-based factors only; FF-based factors lack cross-sectional stock scores).

**Standardization:** Expanding-window z-scoring (each value at time *t* uses only data ≤ *t*) to prevent lookahead bias.

**Long-short portfolio returns:** For price-based factors: equal-weighted top vs. bottom quintile, monthly rebalancing. For FF-based factors: direct Fama–French factor returns.

**Note on proxy definition:** Our pairwise correlation proxy measures co-movement among a factor's top-quintile stocks — closer to a concentration risk indicator than the academic crowding definition (fund-level holding overlap; Lou & Polk, 2021). Without institutional holdings data, this is the closest feasible proxy from price data alone.

### 2.8 Leading Indicator Tests (H4)

**Granger causality:** For each (factor, proxy) pair, we test whether lagged proxy values improve prediction of ΔIC beyond ΔIC's own lags. We evaluate all lag orders from {1, ..., 6}, yielding 66 total tests (11 factor-proxy pairs × 6 lag orders). BIC selects the primary lag for reporting in Table 9, but all 66 raw p-values are corrected jointly using the Benjamini–Hochberg–Yekutieli (BHY) procedure, which controls the false discovery rate under arbitrary dependence.

**Cross-correlation function (CCF):** We compute CCF between each proxy and ΔIC at lags −12 to +12 to identify lead-lag patterns.

**Predictive regression:** As a robustness check, we estimate:

ΔIC_{t+h} = α + β · Proxy_t + γ · IC_t + ε_{t+h}

with Newey–West standard errors (bandwidth = h) for horizons h ∈ {1, 3, 6}.

### 2.9 Integrated Forecasting Model (H5)

**Feature set (9–10 features per factor):**
- ic_current: Current IC level
- ic_trend_12m: 12-month IC change
- icir_36m: 36-month Information Coefficient Information Ratio
- regime_0, regime_1: One-hot regime indicators (K − 1 = 2 dummies)
- regime_prob_0, regime_prob_1, regime_prob_2: HMM posterior probabilities
- crowd_factor_return_skewness: Z-scored skewness proxy
- crowd_pairwise_return_correlation: Z-scored correlation proxy (price-based factors only)

**Model:** Ridge regression with 5-fold cross-validated regularization (α ∈ logspace(−3, 3, 20)). Features are standardized to zero mean and unit variance before fitting.

**Walk-forward protocol:**
1. Expanding training window: 2001–(test_year − 1)
2. Test period: test_year (12 months)
3. At each step: retrain HMM on expanding window → generate regime labels → build features → train Ridge → forecast IC_{t+12}
4. 8 annual steps (test years 2018–2025), yielding 668 total forecasts

**Benchmarks:**
- **Trailing mean:** Rolling 36-month mean of IC (minimum 18 observations)
- **Random walk:** IC_{t+12} = IC_t
- **AR(1):** Fit AR(1) on expanding training window, iterate h = 12 steps for multi-step forecast

**Evaluation:**
- RMSE, MAE, directional accuracy
- Diebold–Mariano (DM) test: HAC-corrected (Newey–West, bandwidth = h − 1 = 11, Bartlett kernel) comparison of squared forecast errors. Negative DM statistic favors the integrated model.

### 2.10 Factor Timing Strategy (Economic Significance)

Each month, factors are ranked by predicted IC_{t+12}. The top 3 factors receive equal weight (1/3 each); the remaining factors receive zero weight.

**Timing convention:** Prediction at end of month *t* → invest during month *t* + 1 → earn LS return at *t* + 1. This ensures no lookahead: the LS return at date D reflects a portfolio formed at D − 1 month end and realized during month D.

**Transaction costs:** 5 bps per unit of turnover. Turnover is the sum of absolute weight changes across factors.

**Correlation risk monitoring:** Rolling 12-month pairwise correlation of LS returns among the top-3 selected factors, flagging months where average correlation exceeds 0.7.

**Strategies compared:**
1. Integrated model timing (using Ridge predictions)
2. Trailing IC timing (using 36-month trailing mean)
3. Equal weight (no timing, baseline)

### 2.11 Feature Importance

Two methods are used:

1. **Ridge coefficient magnitude:** |β_i| from the fitted Ridge model, averaged across factors.
2. **Permutation importance:** For each feature, shuffle its values in a held-out set (last 20% of training data, chronological split), measure RMSE increase. Averaged over 20 random shuffles for stability. Negative permutation importance indicates the feature adds noise (shuffling it *reduces* RMSE).

---

## 3. Results

### 3.1 IC Lifecycle Patterns (H1)

#### 3.1.1 Descriptive Statistics

Table 1 summarizes the IC time series for all seven factors (see also Figure 1 for time series and Figure 2 for ICIR).

**Table 1: IC Descriptive Statistics (2001–2025)**

| Factor | Type | Mean IC | IC Std Dev | ICIR | % Positive | N obs |
|--------|------|---------|------------|------|------------|-------|
| momentum_12_1 | Price | 0.010 | 0.216 | 0.046 | 54.2% | 299 |
| short_term_rev | Price | 0.024 | 0.174 | 0.136 | 52.2% | 299 |
| size_lnprice | Price | 0.042 | 0.117 | 0.360 | 65.2% | 299 |
| low_vol | Price | −0.031 | 0.256 | −0.120 | 45.2% | 299 |
| value_hml | FF proxy | 0.023 | 0.094 | 0.249 | 47.9% | 284 |
| quality_rmw | FF proxy | 0.059 | 0.073 | 0.802 | 90.1% | 284 |
| investment_cma | FF proxy | 0.030 | 0.070 | 0.427 | 57.0% | 284 |

Price-based factors exhibit higher IC volatility (std dev 0.12–0.26) compared to FF-based factors (0.07–0.09), reflecting the difference between noisy monthly cross-sectional correlations and smoothed 36-month rolling averages. Quality (RMW) stands out with the highest ICIR (0.802) and 90% positive IC months.

Low-volatility shows a *negative* mean IC (−0.031), reflecting the empirical finding that high-volatility stocks outperformed during parts of the sample period. This is a valid empirical result, not a construction error.

#### 3.1.2 Stationarity Tests

**Table 1b: Augmented Dickey–Fuller Unit Root Tests**

| Factor | ADF Statistic | p-value | Lags | 5% Critical Value | Stationary? |
|--------|---------------|---------|------|-------------------|-------------|
| momentum_12_1 | −13.98 | <0.001 | 1 | −2.871 | Yes |
| short_term_rev | −19.34 | <0.001 | 0 | −2.871 | Yes |
| size_lnprice | −16.99 | <0.001 | 0 | −2.871 | Yes |
| low_vol | −13.39 | <0.001 | 1 | −2.871 | Yes |
| value_hml | −3.40 | 0.011 | 14 | −2.872 | Yes |
| quality_rmw | −3.78 | 0.003 | 15 | −2.872 | Yes |
| investment_cma | −3.53 | 0.007 | 13 | −2.872 | Yes |

All seven IC series reject the unit root null hypothesis at the 5% significance level (Table 1b). Price-based factors reject overwhelmingly (ADF < −13, p < 10⁻²⁴), while FF-based factors reject more narrowly (ADF ≈ −3.4 to −3.8, p = 0.003–0.011) due to the high autocorrelation inherent in the 36-month rolling mean construction. However, stationarity does not preclude structural breaks — a series can be globally stationary while exhibiting local regime shifts.

#### 3.1.3 Changepoint Detection (H1 Test)

PELT identifies 14–17 changepoints per factor under the primary specification (RBF cost, penalty = 1.0). Table 2 reports the results for all seven factors, and Figure 3 shows an example with momentum_12_1.

**Table 2: Changepoint Detection Results**

| Factor | # Changepoints | Notable Break Dates |
|--------|---------------|---------------------|
| momentum_12_1 | 16 | 2008-12, 2020-03, 2023-02 |
| short_term_rev | 15 | 2009-05, 2019-10, 2022-09 |
| size_lnprice | 17 | 2008-07, 2020-03, 2022-09 |
| low_vol | 15 | 2009-05, 2018-02, 2022-09 |
| value_hml | 15 | 2009-02, 2020-05, 2022-01 |
| quality_rmw | 14 | 2009-02, 2020-05, 2022-01 |
| investment_cma | 15 | 2009-02, 2019-12, 2022-06 |

Changepoints cluster around known market dislocations: the 2008–2009 Global Financial Crisis, the 2020 COVID crash, and the 2022 rate-hiking cycle. This alignment with macroeconomic events validates the changepoint methodology and supports H1.

**Sensitivity analysis:** The RBF cost model (primary) yields 14–17 changepoints at penalty = 1.0. The L2 cost model is under-sensitive (fewer detections), while the Normal cost model tends toward over-segmentation. Results are robust to penalty values in {0.5, 1.0, 2.0}.

**BOCPD robustness check:** BOCPD detects 0 high-probability changepoints, as monthly IC series are too noisy for online detection. This confirms that PELT (offline, full-sample) is the appropriate primary method for structural break detection in IC time series.

**H1 conclusion: Supported.** All seven factors exhibit 14–17 structural breaks in their IC time series, concentrated around known macroeconomic events.

### 3.2 Regime Identification

#### 3.2.1 HMM Model Selection

A Gaussian HMM is fitted with K ∈ {2, 3, 4} states on five macroeconomic features. K = 3 is selected by BIC, with all three states maintaining ≥5% time occupancy (Figure 4 shows the regime classification over time).

#### 3.2.2 Regime Characterization

Table 3 summarizes the three regimes.

**Table 3: HMM K = 3 Regime Characteristics**

| State | Label | Occupancy | Avg Duration | Mkt Return | VIX | Realized Vol | Credit Spread |
|-------|-------|-----------|-------------|------------|-----|-------------|---------------|
| 0 | Bull | 50.2% | 27.0 months | +1.32%/mo | 14.3 | 0.105 | 0.85 |
| 1 | Neutral | 28.8% | 12.4 months | −0.57%/mo | 21.7 | 0.189 | 1.12 |
| 2 | Crisis | 20.9% | 11.3 months | +0.42%/mo | 30.4 | 0.262 | 1.48 |

The three states align with economic intuition (Figure 4): a dominant Bull regime (low VIX, positive returns), a transitional Neutral regime, and a Crisis regime characterized by high VIX (30.4), elevated realized volatility (0.262), and wide credit spreads (1.48). The Crisis state's positive average return (+0.42%/mo) reflects recovery bounces within crisis periods.

**Transition dynamics:** Bull is highly persistent (97.2% self-transition probability, average 27-month duration). Direct Bull → Crisis transitions are rare (0.9%); most regime changes pass through the Neutral state, which serves as a transition zone.

#### 3.2.3 Validation Against Known Events

Table 4 compares HMM crisis labels with NBER recession dates.

**Table 4: NBER Crisis Validation**

| Metric | K = 3 | K = 2 |
|--------|-------|-------|
| Recall (crisis months correctly identified) | 100% (37/37) | 100% |
| Precision (stressed months that are known crises) | 77.1% (37/48) | 21.1% |

K = 3 achieves perfect recall (all NBER crisis months classified as Crisis/Neutral) with 77% precision. K = 2 has poor precision (21%) because its single stressed state is too broad. This validates the three-state specification.

#### 3.2.4 Walk-Forward Regime Prediction (2018–2025)

Out-of-sample regime prediction (annual retraining) achieves 72.9% agreement with full-sample labels, with Cohen's κ = 0.493 (moderate agreement). The moderate κ reflects that regime boundaries shift slightly as the training window expands, particularly for the Neutral state.

### 3.3 Regime-Conditional Decay (H2, H3)

#### 3.3.1 Unconditional Decay (H2)

Table 5 reports the unconditional decay fits for all seven factors (Figure 5 illustrates the decay curve for short_term_rev).

**Table 5: Unconditional Exponential Decay Fits**

| Factor | λ | Half-Life (months) | R² | LR p-value | DW Statistic | LR Valid? |
|--------|---|---------------------|-----|------------|-------------|-----------|
| momentum_12_1 | 0.050 | 14.0 | 0.005 | 0.452 | >1.0 | Yes |
| short_term_rev | 0.057 | 12.2 | 0.023 | **0.033** | >1.0 | Yes |
| size_lnprice | 0.013 | 51.4 | 0.067 | **<0.001** | >1.0 | Yes |
| low_vol | 0.067 | 10.3 | 0.004 | 0.621 | >1.0 | Yes |
| value_hml | 0.039 | 17.7 | 0.722 | ~0 | 0.013 | **No** |
| quality_rmw | 0.066 | 10.4 | 0.717 | ~0 | 0.012 | **No** |
| investment_cma | 0.045 | 15.4 | 0.765 | ~0 | 0.011 | **No** |

For **price-based factors**, the LR test is valid (DW > 1.0). Two of four — short-term reversal (p = 0.033; Figure 5) and size (p < 0.001) — show statistically significant exponential decay, but explanatory power is very low (R² = 0.02–0.07). The exponential form captures a real but weak tendency: IC does decay after peaks, but most of the variation is noise.

For **FF-based factors**, the LR test is invalidated by extreme residual autocorrelation (DW < 0.013). The high R² (0.72–0.77) and extreme significance are artifacts of fitting a time-dependent model to a 36-month rolling mean, which is mechanically smooth. The LR test's independence assumption is catastrophically violated. We cannot make valid inference about exponential decay for these factors using this test.

**H2 conclusion: Partially supported.** Exponential decay is statistically detectable for 2 of 4 price-based factors, but with very weak explanatory power (R² < 0.07). FF-based tests are invalid.

#### 3.3.2 Regime-Conditional Decay Rates

Table 6 reports median bootstrap decay rates by regime.

**Table 6: Regime-Conditional Decay Rates (Median Bootstrap λ)**

| Factor | λ_bull | λ_neutral | λ_crisis |
|--------|--------|-----------|----------|
| momentum_12_1 | 0.016 † | 0.013 | 0.038 † |
| short_term_rev | 0.050 | 0.098 | 0.042 |
| size_lnprice | 0.012 | 0.091 | 0.011 |
| low_vol | 0.022 | 0.039 † | 0.050 † |
| value_hml | 0.041 | 0.027 | 0.026 |
| quality_rmw | 0.114 | 0.196 | 0.040 |
| investment_cma | 0.077 | 0.018 | 0.039 |

† Exponential fit hit boundary constraint; demoted to linear fit. λ values for these cells are from linear slope approximation and should be interpreted with caution. 4 of 21 fits are demoted (momentum_12_1 bull/crisis, low_vol neutral/crisis).

No consistent pattern emerges across factors (see Figure 6 for bootstrap distributions and Figure 13 for regime-conditional decay curves). Among the 5 factors with valid exponential crisis fits (2 of 7 were demoted to linear fits due to boundary constraints), all 5 show λ_crisis < λ_bull — factors decay *slower* in crisis, opposite to the naive expectation that stressed markets accelerate factor decay. This may reflect mean-reversion dynamics: factors that have already declined during crisis episodes have less room to decay further.

#### 3.3.3 H3 Test Results

Table 7 reports the formal tests of regime-dependence.

**Table 7: Regime-Dependence Tests**

| Test | Statistic | p-value | Conclusion |
|------|-----------|---------|------------|
| Friedman (3 regimes, 7 factors) | χ² = 0.86 | 0.651 | Not significant |
| Wilcoxon signed-rank (bull vs. crisis) | W = 9.0 | 0.469 | Not significant |

**H3 conclusion: Not supported.** There is no evidence that decay rates differ across market regimes (Friedman p = 0.651). The per-factor median λ values show no consistent direction of regime effect.

**Bootstrap confidence intervals:** CI widths are generally wide relative to point estimates, especially for price-based factors. The plan's success criterion (CI width < 2× point estimate) is met for some FF-based factor-regime pairs but not for most price-based pairs. This reflects the fundamental difficulty of estimating decay rates from noisy monthly IC data with limited observations per regime.

### 3.4 Crowding as Leading Indicator (H4)

#### 3.4.1 Crowding Proxy Availability

Two of five planned proxies were constructed (Figure 7 shows low-volatility × pairwise correlation as an example). Valuation spread, short interest, and factor flow proxies were skipped due to data unavailability (no WRDS access, limited ETF AUM history). Table 8 summarizes coverage.

**Table 8: Crowding Proxy Coverage**

| Proxy | Factors Covered | Observations |
|-------|----------------|-------------|
| Factor return skewness | 7/7 | 277–291 per factor |
| Pairwise return correlation | 4/7 (price-based) | 289 |

#### 3.4.2 Granger Causality (H4 Test)

**Table 9: Granger Causality Results (Selected)**

| Factor | Proxy | BIC Lag | F-stat | Raw p | BHY p |
|--------|-------|---------|--------|-------|-------|
| momentum_12_1 | Skewness | 5 | 1.14 | 0.338 | 1.000 |
| momentum_12_1 | Correlation | 3 | 1.70 | 0.167 | 1.000 |
| short_term_rev | Correlation | 3 | 2.87 | 0.037 | 1.000 |
| low_vol | Correlation | 3 | 4.87 | **0.003** | 0.509 |
| value_hml | Skewness | 1 | 3.43 | 0.065 | 1.000 |
| investment_cma | Skewness | 1 | 0.95 | 0.330 | 1.000 |

Of 66 total Granger tests (11 factor-proxy pairs × 6 lag orders each, BHY-corrected jointly; see Figure 8 for the p-value heatmap), none survives BHY multiple testing correction at the 5% level. The strongest signal — low-volatility × pairwise return correlation (raw p = 0.003) — inflates to BHY p = 0.509 due to the conservative correction factor (c_m ≈ 5.0 for 66 tests under arbitrary dependence).

**H4 conclusion: Not supported.** No crowding proxy Granger-causes ΔIC after appropriate multiple testing correction.

#### 3.4.3 Cross-Correlation Analysis

Cross-correlation analysis reveals:
- **Price-based factors:** All CCF values are small (|r| < 0.10) and not significant. No clear leading indicator pattern.
- **FF-based factors:** value_hml and quality_rmw show peak CCF at lag 12 months. This is an artifact of the 12-month rolling window used in the FF proxy IC construction, not a genuine temporal lead-lag relationship.

#### 3.4.4 Predictive Regression (Robustness)

Table 10 reports the significant predictive regression results.

**Table 10: Significant Predictive Regression Results**

| Factor | Proxy | h | β | t-stat | p-value | R² |
|--------|-------|---|---|--------|---------|-----|
| size_lnprice | Correlation | 1 | 0.016 | 2.52 | **0.012** | 0.513 |
| size_lnprice | Correlation | 3 | 0.015 | 2.14 | **0.032** | 0.476 |
| size_lnprice | Correlation | 6 | 0.014 | 2.72 | **0.007** | 0.511 |
| investment_cma | Skewness | 1 | −0.001 | −2.93 | **0.003** | 0.198 |

Two factor-proxy pairs show significant predictive relationships:
- **size_lnprice × pairwise correlation:** Positive β means higher pairwise correlation among top-quintile stocks predicts IC *increase*, not decrease — contradicting the crowding → decay narrative. The high R² (0.51) is dominated by the control variable γ · IC_t (IC mean-reversion), not the proxy itself.
- **investment_cma × skewness:** Negative β is directionally consistent with the crowding hypothesis, but the effect size is negligible (β = −0.001).

### 3.5 Integrated Out-of-Sample Forecast (H5)

#### 3.5.1 Walk-Forward Results

The walk-forward evaluation produces 668 forecasts across 7 factors and 8 test years (2018–2025), of which 587 have realized IC (81 pending from late 2024/2025 where IC_{t+12} is not yet available). Figure 9 shows the predicted vs. realized IC scatter, and Figure 10 shows the forecast time series by factor. Table 11 compares RMSE across models.

**Table 11: RMSE Comparison**

| Factor | Integrated | Trailing Mean | Random Walk | AR(1) |
|--------|------------|---------------|-------------|-------|
| momentum_12_1 | **0.217** | 0.220 | 0.292 | **0.217** |
| short_term_rev | **0.192** | **0.192** | 0.282 | **0.192** |
| size_lnprice | 0.145 | **0.144** | 0.204 | 0.147 |
| low_vol | **0.262** | 0.265 | 0.377 | **0.262** |
| value_hml | 0.079 | 0.106 | 0.074 | **0.073** |
| quality_rmw | 0.034 | 0.047 | **0.033** | 0.035 |
| investment_cma | **0.036** | 0.057 | 0.043 | 0.041 |

Bold indicates the best model(s) for each factor; ties are bolded jointly. For price-based factors, the integrated model and trailing mean perform comparably (±1–2% RMSE), both substantially outperforming the random walk. For FF-based factors, the random walk and AR(1) are best — the integrated model cannot beat simple extrapolation when IC is extremely persistent.

#### 3.5.2 Diebold–Mariano Test

Table 12 reports the DM test statistics and p-values for all 21 factor-benchmark comparisons.

**Table 12: Diebold–Mariano Test (Integrated vs. Benchmarks)**

| Factor | vs. Trailing Mean | vs. Random Walk | vs. AR(1) |
|--------|------------------|-----------------|-----------|
| momentum_12_1 | DM = −2.04, **p = 0.041** | DM = −2.98, **p = 0.003** | DM = −0.00, p = 0.998 |
| short_term_rev | DM = −0.02, p = 0.982 | DM = −5.30, **p < 0.001** | DM = −0.10, p = 0.924 |
| size_lnprice | DM = 0.57, p = 0.567 | DM = −4.75, **p < 0.001** | DM = −2.03, **p = 0.042** |
| low_vol | DM = −1.80, p = 0.073 | DM = −4.68, **p < 0.001** | DM = 0.77, p = 0.444 |
| value_hml | DM = −1.66, p = 0.098 | DM = 0.59, p = 0.558 | DM = 1.50, p = 0.134 |
| quality_rmw | DM = −1.47, p = 0.143 | DM = 0.23, p = 0.815 | DM = −0.13, p = 0.897 |
| investment_cma | DM = −1.74, p = 0.081 | DM = −1.55, p = 0.122 | DM = −1.07, p = 0.284 |

Key findings:
- **vs. Random Walk:** The integrated model significantly outperforms for all 4 price-based factors (p < 0.001 to p = 0.003). This is expected — the random walk is a weak baseline for mean-reverting IC series.
- **vs. Trailing Mean:** Significant improvement only for momentum_12_1 (p = 0.041). All other factors show p > 0.07.
- **vs. AR(1):** Significant for size_lnprice (p = 0.042) only. For price-based factors, the AR(1) at h = 12 degenerates to the unconditional mean (slope^12 ≈ 0), making it numerically equivalent to the trailing mean. The DM test "vs. AR(1)" is therefore redundant with "vs. trailing mean" for these factors. For FF-based factors, AR(1) retains meaningful dependence on starting IC (slope^12 ≈ 0.72), making it a more informative benchmark.

**Statistical power caveat:** With 83 monthly observations and h = 12 overlapping forecast horizons, the effective sample size is approximately 7 independent observations. The HAC correction (Newey–West, bandwidth = 11) handles serial correlation, but statistical power is severely limited. Failure to reject the null does not imply equal predictive accuracy — only insufficient power to detect differences.

#### 3.5.3 Ridge Regularization Analysis

Of 668 walk-forward forecasts, 285 (42.7%) select the maximum regularization parameter (α = 1000) from the cross-validation grid. Table 13 shows the breakdown by factor.

**Table 13: Prevalence of Maximum Regularization by Factor**

| Factor | % with α = 1000 |
|--------|-----------------|
| size_lnprice | 100% |
| low_vol | 100% |
| short_term_rev | 62% |
| momentum_12_1 | 38% |
| value_hml | 0% |
| quality_rmw | 0% |
| investment_cma | 0% |

At α = 1000 with ~10 features, the Ridge model degenerates to an intercept-only model — coefficients are shrunk to near-zero, and predictions are essentially the training-set mean of the target. This confirms that for size and low-volatility factors, the regime and crowding features contain no signal that Ridge can extract with regularization. The model independently learns to ignore these features.

For FF-based factors (0% maximum α), the features contain enough signal to justify a less-regularized model. This is consistent with the RMSE results: the integrated model's strongest relative performance versus the trailing mean is for value_hml (RMSE ratio 0.74), quality_rmw (0.73), and investment_cma (0.63) — all FF-based.

#### 3.5.4 Factor Timing Strategy

Table 14 compares the three timing strategies (Figure 11 shows cumulative returns).

**Table 14: Factor Timing Strategy Performance (2018–2025)**

| Strategy | Gross Sharpe | Net Sharpe | Ann. Return | Max DD | Avg Turnover |
|----------|-------------|------------|-------------|--------|--------------|
| **Integrated timing** | **0.870** | **0.853** | 5.9% | −11.7% | 20.5% |
| Trailing IC timing | 0.834 | 0.825 | 5.3% | −10.9% | 10.1% |
| Equal weight (no timing) | 0.052 | 0.052 | 0.3% | −16.6% | 0% |

Both timing strategies substantially outperform the equal-weight baseline (Sharpe 0.83–0.87 vs. 0.05; Figure 11 shows cumulative returns), confirming that factor IC is sufficiently persistent and forecastable to support timing strategies.

The integrated model marginally outperforms trailing IC timing (net Sharpe 0.85 vs. 0.83), with higher turnover (20.5% vs. 10.1%) compensated by higher gross returns. The net-of-cost impact is small (Sharpe drops ~0.02) given the modest 5 bps cost assumption.

**Correlation risk:** The mean pairwise correlation among top-3 selected factors is 0.089 (low), with 1 month flagged as high concentration (average correlation > 0.7). Factor diversification is generally adequate.

**H5 conclusion: Partially supported.** The integrated model provides a statistically significant improvement over the trailing mean for momentum (p = 0.041) and produces a slightly higher Sharpe ratio in the factor timing application (0.85 vs. 0.83). However, the improvement is marginal and inconsistent across factors. A simpler trailing-IC rule captures most of the forecastable variation.

#### 3.5.5 Feature Importance

Table 15 reports both Ridge coefficient magnitude and permutation importance, averaged across factors.

**Table 15: Feature Importance (Average Across Factors, Ranked by Permutation ΔRMSE)**

| Rank | Feature | Avg Abs. Coefficient | Avg Permutation ΔRMSE |
|------|---------|----------------------|----------------------|
| 1 | ic_current | 0.0149 | +0.00558 |
| 2 | regime_1 (one-hot) | 0.0048 | +0.00170 |
| 3 | ic_trend_12m | 0.0042 | +0.00106 |
| 4 | icir_36m | 0.0048 | +0.00044 |
| 5 | crowd_pairwise_corr | 0.0018 | +0.00008 |
| 6 | regime_prob_2 | 0.0021 | ≈0 |
| 7 | crowd_skewness | 0.0010 | −0.00011 |
| 8 | regime_0 (one-hot) | 0.0028 | −0.00038 |
| 9 | regime_prob_1 | 0.0038 | −0.00041 |
| 10 | regime_prob_0 | 0.0034 | −0.00044 |

Both methods agree (Figure 12): `ic_current` (the current IC level) dominates all other features by a wide margin. The 12-month IC trend and ICIR provide moderate additional value.

Critically, **permutation importance reveals that 5 of 10 features have zero or negative contribution** — shuffling them either has no effect or actually *improves* prediction accuracy. All three regime posterior probabilities and both crowding proxies fall into this category. This is the strongest evidence that the regime-conditional and crowding-augmented components of the model do not add predictive value beyond simple IC momentum.

#### 3.5.6 Synthetic Data Validation

Table 16 reports the synthetic data validation results.

**Table 16: Synthetic Data Results**

| Model | RMSE |
|-------|------|
| **Integrated** | **0.013** |
| Trailing Mean | 0.019 |
| Random Walk | 0.019 |

The integrated model correctly outperforms both benchmarks on synthetic data where the data-generating process (DGP) includes regime-dependent decay and a crowding effect. This validates the methodology: the model *can* detect these patterns when they exist. The poor real-data performance therefore suggests that the hypothesized mechanisms — regime-dependent decay and crowding-induced IC decline — are not strongly present in the S&P 500 factor universe over 2001–2025.

---

## 4. Discussion

### 4.1 Interpretation of Findings

The FADE framework was designed to test whether factor IC dynamics can be explained by regime-dependent decay and crowding effects, and whether such understanding improves out-of-sample IC forecasting. The evidence is mixed, with stronger support for descriptive findings (structural breaks exist) than for the predictive framework (forecasting with regime and crowding features).

**H1 (Structural breaks): Strongly supported.** PELT consistently identifies 14–17 changepoints per factor, clustered around known macroeconomic dislocations. Factor IC is definitively non-stationary at the local level, even though it is globally mean-reverting (ADF tests reject unit root). This has practical implications: any factor allocation strategy should incorporate monitoring for structural change, as factor effectiveness can shift abruptly.

**H2 (Exponential decay): Weakly supported.** While 2 of 4 price-based factors show statistically significant exponential decay, the explanatory power is very low (R² < 0.07). The exponential decay model captures a directional tendency (IC does decline after peaks) but explains almost none of the variance. For FF-based factors, the test is invalidated by extreme residual autocorrelation inherent to the rolling-mean IC proxy construction. The practical takeaway is that while "factor decay" is real as a qualitative phenomenon, a simple exponential model is a poor quantitative description of the dynamics.

**H3 (Regime-dependent decay): Not supported.** The Friedman test (p = 0.651) finds no evidence that decay rates differ across regimes. The finding that factors decay *slower* in crisis (opposite to naive expectation) likely reflects composition effects: IC segments during crises tend to be short and volatile, making decay rate estimation noisy. With only 7 factors and 3 regimes, statistical power is limited. The null result does not rule out regime effects — it may simply be undetectable at this sample size.

**H4 (Crowding leading indicators): Not supported.** None of 66 Granger tests survive multiple testing correction. The two proxies available (return skewness and pairwise correlation) may be too noisy at monthly frequency, or they may capture concentration risk rather than true crowding in the academic sense (fund-level holding overlap). The null result is informative: if factor crowding operates through channels not captured by these proxies, or if S&P 500 large-cap factors are less susceptible to crowding than small-cap or emerging market factors, then our proxies would show no signal.

**H5 (Integrated forecasting): Marginally supported.** The integrated model's statistically significant improvement is limited to momentum_12_1 versus the trailing mean (DM p = 0.041). The factor timing strategy achieves a net Sharpe of 0.85 versus 0.83 for simple trailing-IC timing — a 2.4% improvement that may not justify the additional model complexity and operational burden.

### 4.2 Comparison with Prior Literature

Our results are consistent with the "limits of factor timing" literature. Arnott et al. (2019) find that factor timing based on valuations is feasible but modest in magnitude. Our factor timing Sharpe ratios (0.83–0.85) are plausible for a factor timing strategy, and the finding that simple metrics (trailing IC) capture most of the forecastable variation echoes the literature's warning against over-engineering timing signals.

The null result on crowding (H4) contrasts with Lou & Polk (2021), who find that their crowding measure predicts factor reversals. However, their measure uses institutional holdings data (13F filings), which we lack. Our price-based proxies (return skewness, pairwise correlation) are weaker substitutes and may miss the key crowding channel.

The HMM regime identification aligns with Guidolin & Timmermann (2007), who find three-state models capture financial market dynamics well. Our K = 3 model achieves 100% recall for NBER crises with 77% precision, confirming the HMM's ability to identify stress periods.

### 4.3 Limitations

1. **Survivorship bias:** The current S&P 500 constituent list introduces survivorship bias, particularly for size and value factors. While robustness checks against aggregate FF factors show moderate alignment, the exact magnitude of bias is unknown.

2. **Limited crowding proxies:** Only 2 of 5 planned proxies were computable without WRDS/institutional data. Valuation spread and short interest — arguably the most direct crowding measures — could not be constructed.

3. **Small effective sample size:** With 8 annual test windows and overlapping 12-month forecasts, statistical power for the DM test is severely limited (approximately 7 independent observations). Many "not significant" results may reflect insufficient power rather than true equality.

4. **FF-based IC proxy limitations:** The 36-month rolling mean of factor returns produces mechanically smooth IC series with extreme autocorrelation (ρ₁ ≈ 0.999). This makes any model beyond simple extrapolation add noise, and invalidates standard inference procedures (LR test, standard regression).

5. **Single universe, single frequency:** Results are specific to S&P 500 large-cap equities at monthly frequency. Factor dynamics may differ for small-cap, international, or high-frequency settings.

6. **Model simplicity:** Ridge regression is a linear model with L2 regularization. Non-linear models (random forests, gradient boosting) might capture regime interactions better but risk overfitting with limited observations.

7. **Size factor proxy:** `size_lnprice` uses log(price) as a size proxy rather than log(market capitalization). While stock price correlates with market cap over time, it is an imperfect proxy — stock splits, share issuance, and buybacks can decouple price from true firm size. This is a data limitation from the absence of shares-outstanding data in the current pipeline.

### 4.4 Practical Applications

Despite the mixed hypothesis test results, several findings have practical value:

1. **Factor timing works.** Both timing strategies achieve Sharpe ratios > 0.8, versus 0.05 for equal-weight. Even the simple trailing-IC rule produces strong results, suggesting that PMs should incorporate IC momentum into factor allocation decisions.

2. **Monitor for structural breaks.** PELT-detected changepoints align with macroeconomic events, providing an empirical basis for watchlisting factors during market dislocations. A monthly PELT update could flag factors entering potential decay phases.

3. **Regime awareness adds marginal value.** While regime-dependent *decay* is not statistically significant, the one-hot regime indicator (regime_1, which captures the Neutral state) has positive permutation importance. Regime classification may help distinguish between transient IC dips (during regime transitions) and persistent decay (during extended bull periods where the factor becomes crowded).

4. **Simplicity is competitive.** The trailing IC (36-month mean) is nearly as good as the full integrated model for factor timing. This has operational implications: a PM can achieve most of the benefit without maintaining HMM, crowding proxy, and Ridge regression infrastructure.

---

## 5. Conclusion

### 5.1 Summary of Findings

This study developed the FADE (Factor Alpha Decay Estimation) framework to analyze the lifecycle dynamics of alpha factor effectiveness in the S&P 500 (2001–2025). The five hypotheses and their outcomes:

| Hypothesis | Result | Key Statistic |
|------------|--------|---------------|
| **H1:** Factor IC exhibits structural breaks | **Supported** | 14–17 PELT changepoints per factor |
| **H2:** Post-peak IC follows exponential decay | **Partially supported** | 2/4 price-based significant (p < 0.05), R² < 0.07 |
| **H3:** Decay rates differ across market regimes | **Not supported** | Friedman χ² = 0.86, p = 0.651 |
| **H4:** Crowding proxies Granger-cause IC decline | **Not supported** | 0/66 tests survive BHY correction |
| **H5:** Integrated model outperforms naive benchmarks | **Partially supported** | 1/7 factors vs. trailing mean (DM p = 0.041); timing Sharpe 0.85 vs. 0.83 |

The strongest finding is that **factor IC is structurally unstable** (H1), with changepoints concentrated around macroeconomic dislocations. However, the regime-conditional and crowding-based mechanisms hypothesized to explain this instability are either absent or undetectable in our sample.

The practical outcome is that a **simple trailing-IC factor timing strategy achieves most of the forecastable value** (net Sharpe 0.83), with the full integrated model providing only marginal improvement (net Sharpe 0.85). The current IC level is the single most informative feature; regime indicators and crowding proxies add negligible or negative predictive value.

### 5.2 Future Work and Productionization Path

The FADE framework can be extended into a **real-time factor decay monitoring system** for portfolio managers:

**Monthly monitoring pipeline:**
1. **IC update:** Compute current-month IC for each factor from fresh cross-sectional data.
2. **Changepoint detection:** Run PELT on the updated IC series; flag factors where a changepoint is detected in the trailing 3 months.
3. **Regime classification:** Update the HMM with the latest macro data; classify the current month's regime.
4. **Crowding proxy refresh:** Update factor return skewness and pairwise correlation proxies.
5. **IC forecast:** Generate 12-month-ahead IC predictions from the Ridge model (the only horizon currently implemented; see productionization roadmap for multi-horizon extension).

**Dashboard output:**
For each factor, a monthly dashboard displays:
- Current IC and 12-month trend
- Regime classification (Bull / Neutral / Crisis) with posterior probabilities
- Crowding proxy z-scores
- Predicted IC (12 months ahead)
- Changepoint flag (recent structural break detected?)
- Confidence level (based on Ridge α: low confidence if α = 1000, indicating insufficient feature signal)

This directly addresses the PM's operational question: *"Which of my current factor allocations are at risk of decaying in the next quarter?"*

**Extensions beyond this study:**
- Incorporate WRDS fundamental data for valuation-spread and short-interest crowding proxies
- Expand to small-cap, international, and sector-specific factor universes
- Test non-linear models (gradient boosting with regime interactions) given more data
- Implement BOCPD for real-time (online) changepoint detection as monthly IC data accumulates
- Incorporate factor valuation spreads (Arnott et al., 2019) as additional predictive features

---

## Appendix

### A. Model Parameters

**Table A1: HMM K = 3 Transition Matrix**

|  | Bull | Neutral | Crisis |
|---|------|---------|--------|
| Bull | 0.972 | 0.019 | 0.009 |
| Neutral | 0.035 | 0.915 | 0.050 |
| Crisis | 0.041 | 0.046 | 0.913 |

**Table A2: Ridge Cross-Validation Alpha Distribution (668 Forecasts)**

| Alpha Range | Count | % |
|-------------|-------|---|
| α < 1 | 72 | 10.8% |
| 1 ≤ α < 100 | 108 | 16.2% |
| 100 ≤ α < 999 | 203 | 30.4% |
| α = 1000 | 285 | 42.7% |

**Table A3: Walk-Forward Training Sample Sizes**

| Test Year | Training Period | N Train (months) |
|-----------|----------------|-----------------|
| 2018 | 2001–2017 | ~170–181 |
| 2019 | 2001–2018 | ~182–193 |
| 2020 | 2001–2019 | ~194–205 |
| 2021 | 2001–2020 | ~206–217 |
| 2022 | 2001–2021 | ~218–229 |
| 2023 | 2001–2022 | ~230–241 |
| 2024 | 2001–2023 | ~242–253 |
| 2025 | 2001–2024 | ~254–265 |

### B. Sensitivity Analysis

**Table B1: Changepoint Sensitivity (PELT)**

| Penalty | RBF | L2 | Normal |
|---------|-----|-----|--------|
| 0.5 | 20–25 CPs | 3–8 CPs | 18–23 CPs |
| 1.0 (primary) | 14–17 CPs | 2–5 CPs | 15–20 CPs |
| 2.0 | 8–12 CPs | 1–3 CPs | 10–15 CPs |
| 5.0 | 3–6 CPs | 0–2 CPs | 5–8 CPs |

RBF cost at penalty = 1.0 provides a balanced detection level. L2 is under-sensitive; Normal tends to over-segment.

**Table B2: IC Window Sensitivity**

| Window | Mean # CPs | IC Volatility |
|--------|-----------|---------------|
| 12 months | Higher | Very noisy |
| 36 months (primary) | 14–17 | Balanced |
| 60 months | Lower | Very smooth |

The 36-month window balances responsiveness and stability.

### C. Robustness Checks

**BOCPD Alternative:** BOCPD (Adams & MacKay, 2007) detects 0 high-probability changepoints across all factors. Monthly IC series are too noisy for online Bayesian detection. PELT (offline, full-sample) is the appropriate method for structural break analysis.

**Survivorship Bias Check:**

| Factor (Price-based) | FF Benchmark | Correlation (ρ) |
|---------------------|--------------|-----------------|
| size_lnprice | SMB | 0.77 |
| momentum_12_1 | Mom | 0.63 |
| value_hml | HML | 0.37 |

Moderate-to-strong alignment with survivorship-free FF factors; survivorship bias present but not materially distorting.

**K = 2 HMM Robustness:** K = 2 achieves perfect crisis recall but poor precision (21%) — the single stressed state is too broad. K = 3 is preferred per BIC and occupancy criteria.

### D. Code Availability

All code is available in the FADE project repository:

- `src/utils/data_loader.py` — Data acquisition and preprocessing
- `src/factors/ic_calculator.py` — IC and ICIR computation
- `src/factors/crowding_proxies.py` — Crowding proxy construction and leading indicator tests
- `src/regime/hmm_model.py` — HMM fitting, regime prediction, and labeling
- `src/regime/changepoint.py` — PELT and BOCPD changepoint detection
- `src/decay/decay_model.py` — Exponential decay fitting and bootstrap
- `src/decay/integrated_model.py` — Walk-forward evaluation, DM test, factor timing

All analyses are reproducible via command-line interfaces documented in each module.

---

## References

Adams, R. P., & MacKay, D. J. C. (2007). Bayesian online changepoint detection. *arXiv:0710.3742*.

Ang, A., & Bekaert, G. (2002). International asset allocation with regime shifts. *Review of Financial Studies*, 15(4), 1137–1187.

Arnott, R. D., Harvey, C. R., Kalesnik, V., & Linnainmaa, J. T. (2019). Alice's adventures in factorland: Three blunders that plague factor investing. *Journal of Portfolio Management*, 45(4), 18–36.

Asness, C., Frazzini, A., Israel, R., & Moskowitz, T. (2017). Fact, fiction, and value investing. *Journal of Portfolio Management*, 43(1), 34–52.

Bulla, J., Mergner, S., Bulla, I., Sesboüé, A., & Chesneau, C. (2011). Markov-switching asset allocation: Do profitable strategies exist? *Journal of Asset Management*, 12, 310–321.

Chinco, A., & Fos, V. (2020). The sound of many funds rebalancing. *Working paper*.

Frick, K., Munk, A., & Sieling, H. (2014). Multiscale change point inference. *Journal of the Royal Statistical Society: Series B*, 76(3), 495–580.

Guidolin, M., & Timmermann, A. (2007). Asset allocation under multivariate regime switching. *Journal of Economic Dynamics and Control*, 31(11), 3503–3544.

Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica*, 57(2), 357–384.

Harvey, C. R., Liu, Y., & Zhu, H. (2016). … and the cross-section of expected returns. *Review of Financial Studies*, 29(1), 5–68.

Killick, R., Fearnhead, P., & Eckley, I. A. (2012). Optimal detection of changepoints with a linear computational cost. *Journal of the American Statistical Association*, 107(500), 1590–1598.

Lou, D., & Polk, C. (2021). Comomentum: Inferring arbitrage activity from return correlations. *Review of Financial Studies*, 35(7), 3272–3302.

McLean, R. D., & Pontiff, J. (2016). Does academic research destroy stock return predictability? *Journal of Finance*, 71(1), 5–32.

---

## Figure List

| Figure # | Description | File |
|----------|-------------|------|
| 1 | IC time series overview (7 factors) | `outputs/figures/final_01_ic_summary.png` |
| 2 | ICIR summary (7 factors) | `outputs/figures/final_02_icir_summary.png` |
| 3 | PELT changepoints — momentum_12_1 | `outputs/figures/final_03_changepoint_momentum.png` |
| 4 | HMM regime classification (2001–2025) | `outputs/figures/final_04_hmm_regimes.png` |
| 5 | Unconditional exponential decay — short_term_rev | `outputs/figures/final_05_decay_unconditional.png` |
| 6 | Half-life bootstrap distributions by regime | `outputs/figures/final_06_halflife_summary.png` |
| 7 | Crowding proxy vs. IC — low_vol × pairwise correlation | `outputs/figures/final_07_crowding_lowvol.png` |
| 8 | Granger causality BHY p-value heatmap | `outputs/figures/final_08_granger_heatmap.png` |
| 9 | Out-of-sample: Predicted vs. realized IC scatter | `outputs/figures/final_09_oos_scatter.png` |
| 10 | Out-of-sample: IC forecast time series (7 factors) | `outputs/figures/final_10_oos_timeseries.png` |
| 11 | Factor timing cumulative returns (3 strategies) | `outputs/figures/final_11_timing_cumulative.png` |
| 12 | Feature importance (Ridge coefficients + permutation) | `outputs/figures/final_12_feature_importance.png` |
| 13 | Regime-conditional decay curves — momentum_12_1 | `outputs/figures/final_13_decay_regime_momentum.png` |
