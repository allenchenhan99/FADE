# FADE: Factor Alpha Decay Estimation — Project Report

## Research Objective

FADE is a systematic research framework that addresses a core question in quantitative investing:

> **When does a factor's alpha decay, and can we predict it?**

Using 7 equity factors in the S&P 500 universe (2001–2025), we test 5 progressive hypotheses:

| Hypothesis | Question | Conclusion |
|------------|----------|------------|
| H1 | Do structural breaks exist in factor IC? | **Supported** — 14–17 breaks per factor |
| H2 | Does post-peak IC follow exponential decay? | **Partially supported** — 2/4 price-based significant, R²<0.07 |
| H3 | Do decay rates differ across market regimes? | **Not supported** — Friedman p=0.651 |
| H4 | Do crowding proxies lead IC decline? | **Not supported** — 0/66 Granger tests survive BHY |
| H5 | Does an integrated model outperform naive benchmarks OOS? | **Partially supported** — Net Sharpe 0.85 vs 0.83 |

**Practical conclusion:** A simple trailing-IC timing rule captures most forecastable variation. Regime and crowding features add noise rather than signal in the S&P 500 large-cap universe. The honest null results on H3 and H4 are themselves informative research contributions.

---

## Project Architecture

```
FADE/
├── src/
│   ├── utils/data_loader.py          # Data acquisition, factor construction, synthetic DGP
│   ├── factors/ic_calculator.py       # IC, ICIR, descriptive stats, ADF tests
│   ├── factors/crowding_proxies.py    # LS returns, crowding proxies, Granger, CCF, predictive regression
│   ├── regime/hmm_model.py            # Gaussian HMM fit/predict/label, walk-forward, NBER validation
│   ├── regime/changepoint.py          # PELT, BOCPD, segment statistics
│   ├── decay/decay_model.py           # Exponential/linear/constant decay, bootstrap, H3 test
│   └── decay/integrated_model.py      # Feature matrix, Ridge walk-forward, DM test, factor timing
├── tests/                             # 115 unit + regression tests (pytest)
├── data/raw/                          # Equity prices, FF factors, VIX, macro
├── data/processed/                    # IC series, regime labels, crowding proxies, etc.
├── outputs/tables/                    # 23 CSV result tables
├── outputs/figures/                   # 47 PNG figures + 13 final selections
└── Phase/Phase0–Phase7/              # Per-phase execution logs and deliverables
```

**Code:** 4,734 lines across 7 modules | **Tests:** 1,398 lines, 115 tests, 100% pass | **Data:** 7 factors, ~200 stocks, 300 months

---

## Phase 0: Environment Setup & Data Acquisition

### Objective
Establish the data foundation: equity prices, Fama-French factors, macroeconomic indicators, and synthetic validation data.

### Method
- **Equity prices:** ~200 S&P 500 stocks via yfinance, daily adjusted close (2000–2025)
- **FF factors:** FF5 + Momentum from Kenneth French's data library (monthly, 313 months)
- **Macro:** VIX (daily), 10Y/2Y Treasury yields, BAA/AAA corporate yields from FRED
- **Market regime inputs:** 5 features (monthly market return, VIX, realized vol, term spread, credit spread)

### Factor Definitions

| Factor | Type | Construction |
|--------|------|-------------|
| momentum_12_1 | Price-based | 12-month return minus 1-month return |
| short_term_rev | Price-based | Negative 1-month return |
| size_lnprice | Price-based | −log(adjusted price) as size proxy |
| low_vol | Price-based | Inverse of 60-day realized volatility (annualized) |
| value_hml | FF proxy | Rolling 36-month mean of FF HML return |
| quality_rmw | FF proxy | Rolling 36-month mean of FF RMW return |
| investment_cma | FF proxy | Rolling 36-month mean of FF CMA return |

All price-based factor scores are winsorized at ±3σ and z-scored cross-sectionally each month.

### Synthetic Data
A 300-month synthetic IC series with known parameters (A=0.05, λ₀=0.01, λ₁=0.05, c=0.01) and two regime states is generated for method validation throughout the project.

### Known Limitations Documented
- Survivorship bias: hardcoded S&P 500 constituent list (current, not historical)
- Size proxy: log(price) instead of log(market cap)
- 199/200 tickers downloaded (FI failed, likely delisted)

### Output
5 raw data files (16.9 MB) + 13 processed parquet files (8.5 MB)

---

## Phase 1: Factor IC Time Series Construction

### Objective
Compute Information Coefficient (IC) time series for all 7 factors and characterize their statistical properties.

### Method
- **Price-based IC:** Cross-sectional Spearman rank correlation between factor scores and 1-month forward returns, computed monthly with a minimum of 30 common stocks
- **FF proxy IC:** Rolling 36-month mean of FF factor returns (not directly comparable to price-based IC in magnitude; ICIR is the comparable metric)
- **ICIR:** Rolling 36-month IC mean / IC standard deviation

### Key Results

| Factor | Mean IC | IC Vol | ICIR | % Positive |
|--------|---------|--------|------|------------|
| momentum_12_1 | 0.010 | 0.216 | 0.046 | 54.2% |
| short_term_rev | 0.024 | 0.174 | 0.136 | 52.2% |
| size_lnprice | 0.042 | 0.117 | 0.360 | 65.2% |
| low_vol | −0.031 | 0.256 | −0.120 | 45.2% |
| value_hml | 0.023 | 0.094 | 0.249 | 47.9% |
| quality_rmw | 0.059 | 0.073 | 0.802 | 90.1% |
| investment_cma | 0.030 | 0.070 | 0.427 | 57.0% |

- **ADF tests:** All 7 factors reject unit root at 5% level (stationary). Note: stationarity does not preclude structural breaks.
- **Survivorship bias check:** Our size IC vs FF SMB ρ=0.77 (strong), momentum vs FF Mom ρ=0.63 (good), value vs FF HML ρ=0.37 (moderate).
- **low_vol negative IC** (−0.031) means high-vol outperformed in this sample — a valid empirical finding, not a bug.

### Figures

| Figure | Description | Interpretation |
|--------|-------------|----------------|
| `phase1_ic_momentum_12_1.png` | Monthly IC bars + 36m rolling mean ± 1σ band for momentum | IC oscillates around zero with high volatility (σ=0.216); rolling mean occasionally negative during GFC and 2020 |
| `phase1_ic_short_term_rev.png` | Same layout for short-term reversal | Modest positive IC (0.024) with some structural instability post-2015 |
| `phase1_ic_size_lnprice.png` | Same for size (log price) | Most stable positive IC (0.042) with gradual decline from 2010 onward |
| `phase1_ic_low_vol.png` | Same for low volatility | Negative mean IC; high-vol stocks outperformed in this universe |
| `phase1_ic_value_hml.png` | Same for value (HML proxy) | Smooth rolling mean due to 36m window; notable decline post-2018 |
| `phase1_ic_quality_rmw.png` | Same for quality (RMW proxy) | Highest ICIR (0.80); extremely smooth and persistently positive |
| `phase1_ic_investment_cma.png` | Same for investment (CMA proxy) | Moderate and stable, similar smoothness to other FF proxies |
| **`phase1_ic_summary.png`** *(Final Figure 1)* | Spaghetti plot of 36m rolling mean IC for all 7 factors | Shows quality_rmw as the dominant factor; price-based factors more volatile; all factors exhibit time-varying effectiveness — motivating the regime/decay analysis |
| **`phase1_icir_summary.png`** *(Final Figure 2)* | Rolling 36m ICIR for all 7 factors | quality_rmw ICIR consistently >0.5; momentum and low_vol cross zero frequently; demonstrates that risk-adjusted IC is unstable even for the best factors |

---

## Phase 2: Regime Identification (HMM / Changepoint)

### Objective
Identify market regimes via Hidden Markov Model and detect structural breaks in IC series via PELT to test H1.

### HMM Method
- **Features:** 5 macro variables (monthly), StandardScaler normalized
- **Model:** Gaussian HMM with full covariance, 20 random restarts, EM ≤200 iterations
- **Selection:** K=3 chosen by BIC (863,694) with all states >5% occupancy; K=4 rejected (min occupancy <5%)
- **Labeling:** States ordered by mean realized_vol → bull (lowest), neutral, crisis (highest)

### HMM Results (K=3)

| State | Occupancy | Avg Duration | Market Return | VIX | Realized Vol |
|-------|-----------|-------------|---------------|-----|-------------|
| Bull | 50.2% | 27.0 months | +1.32% | 14.3 | 10.5% |
| Neutral | 28.8% | 12.4 months | −0.57% | 21.7 | 18.9% |
| Crisis | 20.9% | 11.3 months | +0.42% | 30.4 | 26.2% |

**Transition matrix:** Bull highly persistent (P=0.963), Crisis also sticky (P=0.913).

**NBER validation:** Recall=100% (all known recessions captured), Precision=77% (37/48 flagged months are known crises).

### PELT Changepoint Detection
- **Algorithm:** PELT with RBF kernel, min_size=12, BIC-type penalty (penalty_multiplier × log(n) × σ²)
- **Result:** 14–17 changepoints per factor IC series
- **Clustering:** Breaks concentrate around GFC (2008), COVID (2020), rate-hiking (2022)
- **H1: Supported** — factor IC is structurally unstable

### Walk-Forward HMM (OOS)
- 2018–2025, retrain every 12 months on expanding window
- Agreement with static model: 72.9%, Cohen's Kappa=0.493 (moderate)

### Figures

| Figure | Description | Interpretation |
|--------|-------------|----------------|
| `phase2_changepoint_momentum_12_1.png` | IC time series with red vertical dashed lines at PELT breakpoints + red horizontal segment means | 17 breakpoints detected; segment means shift dramatically (e.g., positive pre-GFC → negative during GFC → recovery); confirms H1 |
| `phase2_changepoint_short_term_rev.png` | Same for reversal | 14 breakpoints; relatively stable segments with occasional sharp level shifts |
| `phase2_changepoint_size_lnprice.png` | Same for size | 15 breakpoints; clear long-term declining trend in segment means |
| `phase2_changepoint_low_vol.png` | Same for low vol | 16 breakpoints; most volatile IC series with frequent sign changes |
| `phase2_changepoint_value_hml.png` | Same for value | 15 breakpoints; smooth FF proxy shows regime-like mean shifts |
| `phase2_changepoint_quality_rmw.png` | Same for quality | 14 breakpoints; despite high ICIR, structural breaks still present |
| `phase2_changepoint_investment_cma.png` | Same for investment | 16 breakpoints; similar smoothness and break pattern to other FF factors |
| **`phase2_changepoint_momentum_12_1.png`** *(Final Figure 3)* | Selected as representative example | Clearest visual demonstration of structural instability — the breaks cluster around macro events |
| **`phase2_regime_hmm.png`** *(Final Figure 4)* | Three-panel plot: market return with regime shading, VIX with regime shading, regime posterior probabilities (stacked area) | Bull (green) dominates 2003–2007 and 2013–2019; Crisis (red) captures GFC, COVID, 2022 drawdown; Neutral (gold) serves as transition buffer; posterior probabilities show sharp regime transitions at known macro events |

---

## Phase 3: Regime-Conditional Decay Analysis

### Objective
Test H2 (exponential IC decay) and H3 (regime-dependent decay rates).

### Method
- **Post-peak identification:** Find peak rolling mean IC, extract subsequent series. 6/7 factors default to full sample (peak in first 12 months).
- **Decay model:** IC(t) = A·exp(−λt) + c via curve_fit with boundary constraints (|A|≤2, |c|≤2, λ∈[1e-10, 2]). Boundary hits → demote to linear fallback.
- **Model comparison:** Exponential vs linear vs constant, evaluated by AIC/BIC, LR test (χ² df=2), Durbin-Watson for residual autocorrelation.
- **Regime-conditional:** Separate fits per (factor, regime) pair; min 24 months for exponential, else linear fallback.
- **Bootstrap:** Block bootstrap (block=6, n=1000) for half-life confidence intervals.
- **H3 test:** Friedman test on per-factor median λ across 3 regimes (paired, non-parametric).

### H2 Results: Unconditional Decay

| Factor | λ | Half-life (months) | R² | LR p-value | DW | Valid? |
|--------|---|-------------------|-----|-----------|-----|--------|
| momentum_12_1 | 0.005 | 139 | 0.02 | 0.085 | 1.85 | Yes |
| short_term_rev | 0.007 | 99 | 0.03 | **0.033** | 1.72 | Yes |
| size_lnprice | 0.011 | 63 | 0.07 | **<0.001** | 1.91 | Yes |
| low_vol | 0.002 | 347 | 0.01 | 0.324 | 1.68 | Yes |
| value_hml | — | — | 0.77 | <0.001 | **0.009** | **No** (DW≈0) |
| quality_rmw | — | — | 0.72 | <0.001 | **0.013** | **No** (DW≈0) |
| investment_cma | — | — | 0.74 | <0.001 | **0.010** | **No** (DW≈0) |

**H2 conclusion: Partially supported.** 2/4 price-based factors show significant decay, but R²<0.07 — the decay is real but explains almost no variance. FF-based tests are invalidated by extreme residual autocorrelation (DW≈0.01, from the 36-month rolling mean construction).

### H3 Results: Regime-Dependent Decay
- 17/21 fits used exponential; 4 demoted to linear (boundary hit)
- Counter-intuitive finding: λ_crisis < λ_bull for 5/5 valid fits — factors decay **slower** in crisis
- **Friedman test: χ²=0.86, p=0.651 — H3 not supported**
- Wilcoxon pairwise (BHY-corrected): all p>0.375

### Figures

| Figure | Description | Interpretation |
|--------|-------------|----------------|
| `phase3_decay_unconditional_momentum_12_1.png` | IC scatter (blue dots) + fitted red exponential curve with λ, R², half-life annotation | Very flat decay curve (R²=0.02); the exponential captures a slight downward trend but noise dominates |
| **`phase3_decay_unconditional_short_term_rev.png`** *(Final Figure 5)* | Same for reversal | Best visual example of H2: clear downward curvature from ~0.04 to ~0.01 over 20 years, but individual months scatter widely around the fit (R²=0.03) |
| `phase3_decay_unconditional_size_lnprice.png` | Same for size | Strongest decay signal (R²=0.07); visible declining trend in IC over time |
| `phase3_decay_unconditional_low_vol.png` | Same for low vol | Nearly flat; no meaningful decay pattern |
| `phase3_decay_unconditional_value_hml.png` | Same for value | Extremely smooth due to 36m rolling; DW≈0.009 flag shown — LR test invalid |
| `phase3_decay_unconditional_quality_rmw.png` | Same for quality | Same DW issue; apparent "high R²" is artifact of autocorrelated residuals |
| `phase3_decay_unconditional_investment_cma.png` | Same for investment | Same DW issue |
| **`phase3_decay_regime_momentum_12_1.png`** *(Final Figure 13)* | Regime-colored scatter: green=bull, gold=neutral, red=crisis, with separate exponential decay curves per regime | Shows that crisis-regime IC points (red) are not systematically lower or decaying faster than bull-regime points (green) — visual confirmation of H3 null result |
| `phase3_decay_regime_short_term_rev.png` | Same for reversal | Similar overlap across regimes; no clear regime separation in decay behavior |
| `phase3_decay_regime_size_lnprice.png` | Same for size | Size shows regime-colored clusters but decay rates are statistically indistinguishable |
| `phase3_decay_regime_low_vol.png` | Same for low vol | Most scattered; regimes heavily overlapping |
| `phase3_decay_regime_value_hml.png` | Same for value | Smooth and overlapping; regime conditioning adds no visible structure |
| `phase3_decay_regime_quality_rmw.png` | Same for quality | Nearly identical decay curves across regimes |
| `phase3_decay_regime_investment_cma.png` | Same for investment | Same pattern |
| **`phase3_half_life_summary.png`** *(Final Figure 6)* | Grouped bar chart (log scale) of median half-life by regime, with 95% bootstrap CI error bars, for all 7 factors | Error bars are extremely wide (often spanning 1–200+ months); regime bars overlap massively; visually demonstrates why H3 fails — the uncertainty is too large to distinguish regime effects. Quality/RMW and investment/CMA have tightest CIs but still overlap across regimes |

---

## Phase 4: Crowding Proxy Construction & Leading Indicator Test

### Objective
Construct crowding proxies and test H4: do they Granger-cause IC decline?

### Crowding Proxies
1. **factor_return_skewness:** 12-month rolling skewness of factor LS portfolio returns (all 7 factors). Theory: crowding exit creates negative skewness.
2. **pairwise_return_correlation:** Rolling 60-day mean pairwise correlation among top-quintile stocks (4 price-based factors only). Theory: crowded factors have synchronized holdings.
- Both are z-scored using expanding window (no lookahead by construction).
- 3 planned proxies (valuation spread, short interest, factor flow) skipped due to lack of WRDS data.

### H4 Results: Granger Causality
- **66 tests:** 11 (factor, proxy) pairs × 6 lag orders (max_lag=6)
- BHY multiple testing correction (c_m≈5.0 for 66 tests)
- **Result: 0 tests significant after BHY correction**
- Closest: low_vol × pairwise_return_correlation (raw p=0.003, BHY p=0.509)

### Supplementary Analyses
- **CCF:** FF factors show peak at lag 12 — structural artifact of 12-month rolling IC window, not a genuine lead
- **Predictive regression (NW HAC, h∈{1,3,6}):** 4 significant at raw p<0.05, but effect sizes tiny and directions inconsistent; R² driven by IC mean-reversion (γ·IC_t), not proxy contribution

### Figures

| Figure | Description | Interpretation |
|--------|-------------|----------------|
| `phase4_crowding_momentum_12_1_factor_return_skewness.png` | Dual-axis time series: IC (blue) and crowding z-score (red) for momentum × skewness | No visible lead-lag relationship; the two series move independently |
| `phase4_crowding_momentum_12_1_pairwise_return_correlation.png` | Same for momentum × pairwise correlation | Correlation proxy spikes during GFC/COVID but IC doesn't follow predictably |
| `phase4_crowding_short_term_rev_factor_return_skewness.png` | Same for reversal × skewness | Random co-movement; no systematic crowding→decay pattern |
| `phase4_crowding_short_term_rev_pairwise_return_correlation.png` | Same for reversal × pairwise corr | Similar lack of structure |
| `phase4_crowding_size_lnprice_factor_return_skewness.png` | Same for size × skewness | Noisy; no clear relationship |
| `phase4_crowding_size_lnprice_pairwise_return_correlation.png` | Same for size × pairwise corr | Some visual co-movement around GFC but not sustained |
| `phase4_crowding_low_vol_factor_return_skewness.png` | Same for low vol × skewness | The closest to significant (raw p=0.003) but still fails BHY |
| **`phase4_crowding_low_vol_pairwise_return_correlation.png`** *(Final Figure 7)* | Same for low vol × pairwise corr | Selected as "best case" for crowding signal — pairwise correlation rises before IC decline during 2017–2019, but the pattern doesn't replicate across other periods, explaining why Granger test fails after correction |
| `phase4_crowding_value_hml_factor_return_skewness.png` | Same for value × skewness | Smooth IC (FF proxy) with noisy skewness; no relationship |
| `phase4_crowding_quality_rmw_factor_return_skewness.png` | Same for quality × skewness | Quality IC too stable for any crowding proxy to explain its variation |
| `phase4_crowding_investment_cma_factor_return_skewness.png` | Same for investment × skewness | Same pattern as other FF factors |
| **`phase4_granger_heatmap.png`** *(Final Figure 8)* | Heatmap of BIC-optimal lag Granger p-values; rows = factors, columns = proxies; color scale from green (low p) to red (high p); BHY threshold marked | Mostly red/orange (p>0.10); the one green cell (low_vol × pairwise_corr) fades to non-significance after BHY correction; visually confirms H4 null result across the entire factor-proxy matrix |

---

## Phase 5: Integrated Model & Out-of-Sample Validation

### Objective
Combine all signals into a predictive model and test H5 via walk-forward evaluation.

### Feature Matrix (9–10 features per factor)
- **IC features:** ic_current, ic_trend_12m, icir_36m
- **Regime features:** 2 one-hot dummies (bull, neutral; crisis=base), 3 posterior probabilities
- **Crowding features:** 1–2 z-scored proxies (price-based: 2 proxies = 10 features; FF-based: 1 proxy = 9 features)
- **Target:** IC_{t+12} (12-month-ahead realized IC)

### Walk-Forward Design
- 8 expanding windows: train through 2017→2024, test 2018→2025
- HMM retrained at each step on expanding window (no lookahead)
- RidgeCV with alpha grid = np.logspace(−3, 3, 20), 5-fold CV
- 668 total forecasts, 587 with realized IC (81 pending from late 2024–2025)

### Benchmarks
1. **Trailing mean:** 36-month rolling mean of IC
2. **Random walk:** IC_{t+12} = IC_t
3. **AR(1):** Expanding-window AR(1), iterated 12 steps. Note: for price-based factors, slope^12 ≈ 0 → collapses to trailing mean.

### H5 Results: Diebold-Mariano Tests (HAC, bandwidth=11)

| Factor | RMSE (Integrated) | vs Trailing Mean | vs Random Walk | vs AR(1) |
|--------|-------------------|-----------------|----------------|----------|
| momentum_12_1 | 0.217 | **p=0.041** | **p=0.003** | p=0.998 |
| short_term_rev | 0.192 | p=0.982 | **p<0.001** | p=0.924 |
| size_lnprice | 0.145 | p=0.567 | **p<0.001** | **p=0.042** |
| low_vol | 0.262 | p=0.073 | **p<0.001** | p=0.444 |
| value_hml | 0.079 | p=0.098 | p=0.558 | p=0.134 |
| quality_rmw | 0.034 | p=0.143 | p=0.815 | p=0.897 |
| investment_cma | 0.036 | p=0.081 | p=0.122 | p=0.284 |

**H5 conclusion: Partially supported.** Significant vs random walk (4/7, all price-based), vs trailing mean (1/7, momentum only), vs AR(1) (2/7). The improvement is marginal and inconsistent.

### Ridge Alpha Tells a Story
- 42.7% of forecasts select alpha=1000 (maximum) → model degenerates to intercept-only
- size_lnprice and low_vol: 100% degenerate; FF-based: 0%
- The model independently learns that regime/crowding features are noise for most factors

### Feature Importance

| Rank | Feature | Avg Permutation ΔRMSE |
|------|---------|----------------------|
| 1 | ic_current | +0.00558 |
| 2 | regime_1 (one-hot) | +0.00170 |
| 3 | ic_trend_12m | +0.00106 |
| 4 | icir_36m | +0.00044 |
| 5 | crowd_pairwise_corr | +0.00008 |
| 6–10 | regime posteriors, crowd_skewness | ≤0 (shuffling improves RMSE) |

Only 5/10 features contribute positively; the rest add noise.

### Factor Timing Strategy

| Strategy | Net Sharpe | Ann. Return | Max DD | Avg Turnover |
|----------|-----------|-------------|--------|-------------|
| **Integrated timing** | **0.853** | 5.9% | −11.7% | 20.5% |
| Trailing IC timing | 0.825 | 5.3% | −10.9% | 10.1% |
| Equal weight (no timing) | 0.052 | 0.3% | −16.6% | 0% |

Any timing strategy dramatically beats equal weight; integrated vs trailing IC is marginal (+0.03 Sharpe, +0.6% return for 2× turnover).

### Figures

| Figure | Description | Interpretation |
|--------|-------------|----------------|
| **`phase5_oos_scatter.png`** *(Final Figure 9)* | 7-panel scatter plot: predicted IC (x-axis) vs realized IC (y-axis) for each factor, with 45° reference line | Points cluster near the center with wide dispersion; momentum and value show slight positive correlation between predicted and realized; size and low_vol show almost no relationship — consistent with alpha=1000 degeneration |
| **`phase5_oos_timeseries.png`** *(Final Figure 10)* | 7-panel time series: realized IC (blue), integrated forecast (red), trailing mean (green dashed) over 2018–2025 | For FF-based factors, the integrated model (red) closely tracks trailing mean (green) — they're nearly identical. For price-based factors, the model provides modest differentiation. The most visible improvement is for momentum during 2020–2021 |
| **`phase5_timing_cumulative.png`** *(Final Figure 11)* | Cumulative return chart for 3 strategies over 96 months (2018–2025) | Both timing strategies (integrated=red, trailing=blue) rise steadily to ~50% cumulative return; equal weight (gray) is flat near zero; the gap between red and blue is small but persistent; maximum drawdown visible during 2022 for all strategies |
| **`phase5_feature_importance.png`** *(Final Figure 12)* | Dual bar chart: Ridge coefficient magnitude (left) and permutation importance (right) for each feature, averaged across 7 factors | ic_current towers above all others in both metrics; regime_1 one-hot is a distant second; regime posteriors and crowding proxies are near zero or negative on permutation importance — visual proof that the integrated model's added complexity yields minimal signal beyond simple IC persistence |

---

## Phase 6: Write-up & Proposal Finalization

### Deliverables

1. **`research_report.md`** (~30 pages, 16 tables, 13 figures)
   - Self-contained academic-style report: Executive Summary → Introduction (8 citations, 3 contributions) → Data & Methodology (11 subsections) → Results (5 subsections) → Discussion (7 limitations, 4 practical applications) → Conclusion → Appendix (model parameters, sensitivity, robustness) → References (13 citations)
   - All statistical claims include test name, statistic, p-value, and effect size

2. **`presentation_outline.md`** (20 slides + 5 backup for 30-minute presentation)
   - Slide flow: Motivation → 5 Hypotheses → Data → H1–H4 Results → H5 Setup/Results → Regularization Story → Feature Importance → Timing Strategy → Synthetic Validation → Takeaways → Productionization → Limitations

3. **`productionization_roadmap.md`** (monthly pipeline architecture)
   - 7-step pipeline: Data Ingestion → IC Computation → Changepoint Detection → Regime Classification → Crowding Update → IC Forecast → Factor Timing Signal
   - Dashboard design with lifecycle position logic (Expanding/Stable/Decaying/Bottoming)
   - 3-tier alert system (Critical/Warning/Normal)
   - Near/medium/long-term extension roadmap (WRDS, non-linear models, international universes, continuous optimization)

### 13 Final Figures Selected

| # | File | Source | What It Shows |
|---|------|--------|--------------|
| 1 | final_01_ic_summary.png | Phase 1 | All 7 factors' rolling mean IC — establishes the time-varying nature of factor effectiveness |
| 2 | final_02_icir_summary.png | Phase 1 | Risk-adjusted IC instability — even quality_rmw fluctuates |
| 3 | final_03_changepoint_momentum.png | Phase 2 | PELT breakpoints on momentum — direct H1 evidence |
| 4 | final_04_hmm_regimes.png | Phase 2 | 3-state regime classification — the regime backbone of the framework |
| 5 | final_05_decay_unconditional.png | Phase 3 | Exponential decay on reversal — best H2 visual example |
| 6 | final_06_halflife_summary.png | Phase 3 | Bootstrap CIs by regime — visually explains H3 failure (overlapping intervals) |
| 7 | final_07_crowding_lowvol.png | Phase 4 | Best-case crowding signal — still insufficient for H4 |
| 8 | final_08_granger_heatmap.png | Phase 4 | Full Granger p-value matrix — H4 null result at a glance |
| 9 | final_09_oos_scatter.png | Phase 5 | Predicted vs realized IC — H5 accuracy assessment |
| 10 | final_10_oos_timeseries.png | Phase 5 | Forecast tracking over time — shows model closely follows trailing mean |
| 11 | final_11_timing_cumulative.png | Phase 5 | Economic significance — both timing strategies beat equal weight |
| 12 | final_12_feature_importance.png | Phase 5 | ic_current dominance — explains why simplicity wins |
| 13 | final_13_decay_regime_momentum.png | Phase 3 | Regime-colored decay — visually confirms H3 null (regimes overlap) |

---

## Phase 7: Testing & Quality Assurance

### Objective
Build comprehensive test infrastructure to validate all pipeline components and pin key output values.

### Test Infrastructure
- **Framework:** pytest 9.0 + pytest-cov 7.0
- **Configuration:** pytest.ini with verbose output, short tracebacks
- **Fixtures:** 10 shared fixtures in conftest.py (synthetic IC, prices, factor scores, regime labels, market features, crowding proxies) — all deterministic (seed=42), no disk I/O

### Test Summary: 115 passed, 0 failed (~10 seconds)

| Module | Test File | Tests | Key Properties Verified |
|--------|-----------|-------|------------------------|
| data_loader | test_data_loader.py | 8 | Path constants, synthetic DGP parameters, data loading |
| ic_calculator | test_ic_calculator.py | 14 | IC∈[−1,1], min 30 stocks threshold, ICIR=mean/std, FF proxy n_stocks=0 |
| hmm_model | test_hmm_model.py | 15 | Model convergence, posterior ∑=1, K=3→{bull,neutral,crisis}, crisis=highest vol, reproducibility (seed=42) |
| changepoint | test_changepoint.py | 14 | Known-shift detection (±12m tolerance), penalty monotonicity, BOCPD probability∈[0,1] |
| decay_model | test_decay_model.py | 18 | Parameter recovery (A,λ,c), half-life=ln(2)/λ, DW∈[0,4], boundary detection, bootstrap CI covers true value |
| crowding_proxies | test_crowding_proxies.py | 8 | ALL_FACTORS consistency, expanding z-score no-lookahead, quintile split ~20% |
| integrated_model | test_integrated_model.py | 13 | Feature count ≤10, target=IC shift 12m, Ridge α>0, trailing mean=rolling mean, random walk=identity |
| **Regression** | test_regression.py | 11 | DM test row count=21, momentum vs trail p<0.05, net Sharpe∈(0.7,1.0), Granger lag≤6, BHY all p>0.05, ic_current top importance |

### Design Principles
1. **Synthetic-first:** Unit tests use fixture-generated data — no dependency on processed data files
2. **Property-based:** Test mathematical invariants (IC range, probability sums) rather than exact floating-point values
3. **Golden pinning:** Regression tests read existing CSV outputs and assert key summary statistics haven't drifted
4. **No-lookahead verification:** Explicitly test expanding-window z-scores and 12-month target shift

---

## Summary of Findings

| Hypothesis | Result | Evidence | Practical Implication |
|------------|--------|----------|----------------------|
| H1: Structural breaks | **Supported** | 14–17 PELT changepoints per factor, clustering at macro events | Monitor for changepoints; factor effectiveness is not permanent |
| H2: Exponential decay | **Partially supported** | 2/4 price-based significant (p<0.05), R²=0.02–0.07; FF tests invalid (DW≈0) | Decay exists qualitatively but is too weak for quantitative use |
| H3: Regime-dependent decay | **Not supported** | Friedman χ²=0.86, p=0.651; bootstrap CIs heavily overlapping | Regime conditioning does not improve decay forecasts |
| H4: Crowding leads IC decline | **Not supported** | 0/66 Granger tests significant after BHY; CCF, regression also null | MVP crowding proxies (skewness, correlation) insufficient; need fund-level data |
| H5: Integrated OOS outperformance | **Partially supported** | Net Sharpe 0.85 vs 0.83; DM significant for 1/7 vs trailing mean | Marginal improvement; complexity not justified for most factors |

**Bottom line:** For S&P 500 factor timing, `ic_current` (simple trailing IC) captures most forecastable variation. The full regime-crowding-Ridge machinery adds marginal value at best. The framework's value lies in (1) the systematic diagnostic pipeline, (2) the honest quantification of what does *not* work, and (3) the infrastructure for richer signal sets (WRDS data, international markets) in future extensions.
