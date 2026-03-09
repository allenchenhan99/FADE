# Phase 4: Crowding Proxy Construction & Leading Indicator Test — Execution Log

## Execution Date
2026-03-08

## Task Completion Log

| Task | Status | Notes |
|------|--------|-------|
| Task 0: MVP checkpoint | Done | factor_return_skewness (7/7 factors) + pairwise_return_correlation (4/4 price-based) validated end-to-end |
| Task 1: Write `src/factors/crowding_proxies.py` | Done | All functions: LS returns, skewness, pairwise corr, standardization, Granger, CCF, predictive regression, visualization, summary |
| Task 2: Construct factor long-short portfolio returns | Done | 2,135 total obs (7 factors). Price-based: top/bottom quintile equal-weighted. FF-based: direct FF returns |
| Task 3: Compute all feasible crowding proxies | Done | 2 MVP proxies computed. Valuation spread, short interest, factor flow skipped (no data) |
| Task 4: Standardize crowding proxies | Done | Expanding window z-score, no lookahead. 277-291 valid z-scored obs per (factor, proxy) |
| Task 5: Visualize crowding proxies vs IC | Done | 11 dual-axis plots saved |
| Task 6: Run Granger causality tests (H4) | Done | 66 tests, 0 significant after BHY correction |
| Task 7: Cross-correlation analysis | Done | 275 (factor, proxy, lag) combinations |
| Task 8: Predictive regression | Done | 33 regressions, 4 significant at p<0.05 |
| Task 9: Summary table | Done | 14 (factor, proxy) pairs assessed |
| Phase 4 README.md written | Done | This file |

## Key Results

### Crowding Proxy Availability

| Proxy | Factors Covered | N obs | Notes |
|-------|----------------|-------|-------|
| factor_return_skewness | 7/7 (all) | 277-291 | Rolling 12-month skewness of LS portfolio returns |
| pairwise_return_correlation | 4/7 (price-based only) | 289 | Average rolling 60-day pairwise correlation among top-quintile stocks |
| valuation_spread | 0/7 | — | Skipped: requires WRDS/fundamental data |
| short_interest_spread | 0/7 | — | Skipped: requires WRDS/API |
| factor_flow_proxy | 0/7 | — | Skipped: limited ETF AUM history |

**Success criterion "≥2 proxies per factor":** Met for 4 price-based factors (skewness + pairwise corr). FF-based factors have only 1 proxy (skewness). This is because FF factors lack cross-sectional stock scores needed for pairwise correlation.

### H4: Granger Causality Results

**H4 conclusion: NOT significant.** No crowding proxy Granger-causes ΔIC after BHY multiple testing correction.

| Factor | Proxy | BIC-Optimal Lag | F-stat | Raw p | BHY p |
|--------|-------|-----------------|--------|-------|-------|
| momentum_12_1 | factor_return_skewness | 5 | 1.14 | 0.338 | 1.000 |
| momentum_12_1 | pairwise_return_correlation | 3 | 1.70 | 0.167 | 1.000 |
| short_term_rev | factor_return_skewness | 3 | 1.74 | 0.160 | 1.000 |
| short_term_rev | pairwise_return_correlation | 3 | 2.87 | 0.037 | 1.000 |
| size_lnprice | factor_return_skewness | 4 | 0.76 | 0.553 | 1.000 |
| size_lnprice | pairwise_return_correlation | 4 | 1.83 | 0.123 | 1.000 |
| low_vol | factor_return_skewness | 5 | 1.81 | 0.112 | 1.000 |
| **low_vol** | **pairwise_return_correlation** | **3** | **4.87** | **0.003** | **0.509** |
| value_hml | factor_return_skewness | 1 | 3.43 | 0.065 | 1.000 |
| quality_rmw | factor_return_skewness | 1 | 2.27 | 0.133 | 1.000 |
| investment_cma | factor_return_skewness | 1 | 0.95 | 0.330 | 1.000 |

**Closest to significance:** `low_vol × pairwise_return_correlation` (raw p=0.003, BHY=0.509). This is the strongest signal but does not survive multiple testing correction.

### Cross-Correlation Analysis

| Factor | Proxy | Peak Lag | Peak CCF | p-value |
|--------|-------|----------|----------|---------|
| momentum_12_1 | factor_return_skewness | -3 | 0.045 | 0.462 |
| momentum_12_1 | pairwise_return_correlation | 12 | 0.068 | 0.262 |
| short_term_rev | factor_return_skewness | 3 | -0.065 | 0.283 |
| short_term_rev | pairwise_return_correlation | -3 | -0.084 | 0.155 |
| size_lnprice | factor_return_skewness | 0 | -0.038 | 0.534 |
| size_lnprice | pairwise_return_correlation | 0 | 0.057 | 0.331 |
| low_vol | factor_return_skewness | 5 | 0.044 | 0.472 |
| low_vol | pairwise_return_correlation | 0 | -0.096 | 0.104 |
| **value_hml** | **factor_return_skewness** | **12** | **-0.256** | **<0.001** |
| **quality_rmw** | **factor_return_skewness** | **12** | **0.302** | **<0.001** |
| **investment_cma** | **factor_return_skewness** | **-2** | **-0.271** | **<0.001** |

**FF-based factor CCF peaks at lag ±12:** value_hml and quality_rmw show peak CCF at lag 12 months. This reflects the 12-month rolling window used in FF proxy IC construction, not a genuine leading indicator relationship. investment_cma peaks at lag -2 (proxy lags IC change), which is the wrong direction for a leading indicator.

**Price-based factors:** All CCF values are small (|r| < 0.10) and not significant. No clear leading indicator pattern.

### Predictive Regression (Newey-West)

ΔIC_{t+h} = α + β·Proxy_t + γ·IC_t + ε_{t+h}

| Factor | Proxy | h | β | t-stat | p-value | R² |
|--------|-------|---|---|--------|---------|-----|
| **size_lnprice** | **pairwise_return_correlation** | **1** | **0.016** | **2.52** | **0.012** | 0.513 |
| **size_lnprice** | **pairwise_return_correlation** | **3** | **0.015** | **2.14** | **0.032** | 0.476 |
| **size_lnprice** | **pairwise_return_correlation** | **6** | **0.014** | **2.72** | **0.007** | 0.511 |
| **investment_cma** | **factor_return_skewness** | **1** | **-0.001** | **-2.93** | **0.003** | 0.198 |

**Interpretation:**
- **size_lnprice × pairwise_return_correlation:** Positive β means higher pairwise correlation among top-quintile size stocks predicts IC *increase*, not decrease. This contradicts the crowding → decay narrative. The high R² (0.51) is dominated by γ·IC_t (IC mean-reversion), not the proxy.
- **investment_cma × factor_return_skewness:** Negative β means higher skewness predicts IC *decrease*. Direction is consistent with crowding hypothesis, but effect size is tiny (β = -0.001).

### Leading Indicator Summary

| Factor | Evidence | Best Signal |
|--------|----------|-------------|
| momentum_12_1 | Weak | No proxy significant |
| short_term_rev | Weak | No proxy significant |
| size_lnprice | **Moderate** | Pairwise correlation (regression p=0.012), but wrong sign for crowding story |
| low_vol | Weak | Pairwise correlation (Granger raw p=0.003, BHY=0.51) |
| value_hml | Weak | CCF peak at lag 12 is artifact of FF rolling window |
| quality_rmw | Weak | CCF peak at lag 12 is artifact of FF rolling window |
| investment_cma | **Moderate** | Skewness regression (p=0.003), correct sign, tiny effect |

## Success Criteria Assessment

1. **"≥2 proxies per factor":** Partially met — 4 price-based have 2 proxies, 3 FF-based have only 1.
2. **"Granger tests with BHY correction":** Met — 66 tests run, BHY applied.
3. **"≥1 proxy significant (BHY p<0.05)":** **NOT met** — no proxy survives BHY correction. Closest: low_vol × pairwise_corr (BHY p=0.51).
4. **"No lookahead bias":** Met — expanding window z-scoring verified.
5. **"CCF peaks align with Granger":** Partially — low_vol peak at lag 0, Granger optimal lag 3. For most pairs, both show weak/non-significant results, so "alignment" is vacuous.

## Files Created

- `src/factors/crowding_proxies.py` — All crowding proxy computation, tests, visualization
- `data/processed/factor_ls_returns.parquet` — Factor long-short monthly returns (2,135 obs)
- `data/processed/crowding_proxies.parquet` — Z-scored crowding proxies (3,258 obs)
- `outputs/tables/granger_causality_results.csv` — 66 Granger test results with BHY
- `outputs/tables/cross_correlation_results.csv` — 275 CCF values
- `outputs/tables/predictive_regression_results.csv` — 33 regression results
- `outputs/tables/leading_indicator_summary.csv` — Per-factor evidence summary
- `outputs/figures/phase4_crowding_*.png` — 11 dual-axis IC vs proxy plots
- `outputs/figures/phase4_granger_heatmap.png` — BHY p-value heatmap

## Methodological Notes

1. **FF factors have only 1 proxy:** Pairwise return correlation requires cross-sectional stock scores to identify top-quintile stocks. FF-based factors (value_hml, quality_rmw, investment_cma) are aggregate factor returns without stock-level scores, so this proxy is infeasible for them.

2. **Date alignment fix:** FF factor returns use first-of-month dates while IC series uses month-end. All FF-based long-short returns are normalized to month-end via `pd.offsets.MonthEnd(0)` for proper alignment.

3. **Pairwise correlation computation:** Rebalances top-quintile membership every 3 months to reduce noise while maintaining responsiveness. Uses 60-trading-day rolling correlation window.

4. **BHY correction is conservative:** With 66 tests and the BHY harmonic correction factor (c_m ≈ 5.0 for m=66), even a raw p=0.003 inflates to BHY p=0.51. This is the correct approach given correlation among tests across lags.

5. **FF-based CCF artifacts:** The 12-month peak lag in value_hml and quality_rmw CCF reflects the 12-month rolling window used to construct FF proxy IC, not a genuine temporal lead. This is a known structural artifact of the IC proxy methodology.

6. **Predictive regression R² interpretation:** The high R² (0.51) for size_lnprice is driven by γ·IC_t (mean-reversion in IC), not by β·Proxy_t. The proxy's incremental contribution is marginal.

7. **H4 null result is informative:** The absence of Granger causality between these two crowding proxies and IC is a valid empirical finding. Possible explanations: (a) crowding operates through channels not captured by skewness/correlation, (b) crowding effects are too noisy at monthly frequency, (c) the S&P 500 universe is less susceptible to factor crowding than small-cap or emerging markets.

8. **MVP-only limitation:** Only 2 of 5 planned proxies were computed. Valuation spread, short interest, and factor flow proxies were skipped due to data unavailability. These may capture crowding mechanisms that skewness and correlation miss.

9. **Pairwise correlation proxy vs academic crowding definition:** Our `pairwise_return_correlation` measures co-movement among the top-quintile stocks of each factor, not correlation among fund-level strategies holding the same factor. The academic crowding literature (e.g., Lou & Polk 2021, Chinco & Fos 2020) defines crowding as overlap in institutional holdings or co-movement of strategy-level returns. Our proxy is closer to a **concentration risk** indicator — it measures whether the factor's top portfolio is exposed to common shocks (e.g., sector concentration in size → all small-caps move together). Without fund-level holding or flow data, this is the closest feasible proxy from price data alone. The distinction matters: high pairwise correlation can arise from sector clustering (structural, not crowding) or from herding (genuine crowding). We cannot distinguish these mechanisms with price data.

10. **BIC lag selection not systematically biased:** BIC selects lag 1 for 3/11 pairs (all FF-based) and lag 3-5 for the remaining 8 pairs (price-based). This reflects genuine differences in lead-lag structure rather than a systematic BIC penalty bias. FF-based factors have smoother IC (36-month rolling mean), so shorter lags dominate. Price-based factors with noisier IC benefit from longer lag aggregation.
