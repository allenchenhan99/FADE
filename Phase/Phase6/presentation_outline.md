# FADE: Factor Alpha Decay Estimation — Presentation Outline

**Format:** 30-minute research presentation (20 slides + Q&A)

---

## Slide 1: Title
- **Factor Alpha Decay Estimation (FADE): Regime-Conditional IC Lifecycle Analysis and Predictive Framework**
- Author, Date
- One-line summary: *Systematic framework for analyzing when and why factor effectiveness decays*

## Slide 2: Motivation — Why Factor Decay Matters
- Factor IC is not stationary: factors work, then stop working
- PMs and allocators need to know *when* to rotate out of decaying factors
- Three candidate mechanisms: crowding, regime shifts, structural change
- Research question: Can we forecast factor IC decline using regime and crowding signals?

## Slide 3: Research Framework — 5 Hypotheses
- H1: Structural breaks exist in factor IC
- H2: Post-peak IC follows exponential decay
- H3: Decay rates depend on market regime (HMM)
- H4: Crowding proxies lead IC decline
- H5: Integrated model outperforms naive benchmarks OOS
- Visual: flowchart from IC construction → regime → decay → crowding → forecast

## Slide 4: Data Overview
- S&P 500, 2001–2025 (~200 stocks, monthly)
- 7 factors: 4 price-based (momentum, reversal, size, low-vol) + 3 FF-based (value, quality, investment)
- IC = Spearman rank correlation (price-based) or rolling 36m factor return (FF-based)
- Macro features for HMM: mkt return, VIX, realized vol, term spread, credit spread

## Slide 5: H1 Results — Structural Breaks Are Pervasive
- PELT changepoint detection: 14–17 breaks per factor
- Visual: IC time series with changepoint markers for 2–3 factors
- Breaks cluster around GFC (2008), COVID (2020), rate-hiking (2022)
- **H1: Supported**

## Slide 6: Regime Identification — HMM K=3
- Three states: Bull (50%), Neutral (29%), Crisis (21%)
- Visual: regime classification over time with color shading
- NBER validation: 100% recall, 77% precision for crisis months
- Bull highly persistent (27-month avg duration)

## Slide 7: H2 Results — Exponential Decay Is Weak
- 2/4 price-based factors show significant decay (size, reversal)
- R² < 0.07 — decay is real but explains almost no variance
- FF-based tests invalid (extreme autocorrelation in 36m rolling mean)
- **H2: Partially supported — qualitative phenomenon, poor quantitative fit**

## Slide 8: H3 Results — No Regime Effect on Decay
- Regime-conditional λ values: no consistent pattern
- Counter-intuitive: factors decay *slower* in crisis
- Friedman test: χ² = 0.86, p = 0.651
- **H3: Not supported**

## Slide 9: H4 Results — Crowding Proxies Are Not Leading Indicators
- 2 proxies: return skewness (all 7), pairwise correlation (4 price-based)
- 66 Granger tests → 0 survive BHY correction
- Closest: low-vol × correlation (raw p = 0.003, BHY p = 0.51)
- **H4: Not supported**

## Slide 10: H4 Discussion — Why the Null Result?
- Our proxies measure concentration risk, not true crowding (fund-level overlap)
- Missing: valuation spread, short interest (require WRDS)
- S&P 500 large-cap may be less susceptible to crowding than small-cap
- Monthly frequency may be too coarse to detect crowding dynamics

## Slide 11: H5 Setup — Walk-Forward Evaluation
- 8 annual expanding windows (test 2018–2025)
- HMM retrained at each step (no lookahead)
- Ridge regression with 9–10 features: IC + regime + crowding
- 3 benchmarks: trailing mean, random walk, AR(1)

## Slide 12: H5 Results — RMSE Comparison
- Table: Integrated vs. benchmarks by factor
- Integrated beats trailing mean for FF-based (RMSE ratio 0.63–0.75)
- Ties trailing mean for price-based
- Random walk wins for FF-based (very smooth IC → persistence is king)

## Slide 13: H5 Results — Diebold-Mariano Tests
- vs. Trailing Mean: significant only for momentum (p = 0.041)
- vs. Random Walk: significant for 4/7 (all price-based)
- Statistical power caveat: ~7 effective observations
- **H5: Partially supported — marginal, inconsistent**

## Slide 14: Ridge Regularization Tells a Story
- 43% of forecasts select α = 1000 (maximum regularization)
- size and low-vol: 100% → model degenerates to intercept-only
- FF-based: 0% → features contain some signal
- Interpretation: model independently learns regime/crowding features are noise

## Slide 15: Feature Importance — What Actually Matters?
- Permutation importance: only 4/10 features have positive contribution
- ic_current dominates (+0.006 ΔRMSE)
- regime_1 one-hot: moderate positive (+0.002)
- Crowding proxies: zero or negative contribution
- Visual: dual bar chart (Ridge coef vs. permutation importance)

## Slide 16: Factor Timing Strategy — Economic Significance
- Integrated timing: Net Sharpe 0.85
- Trailing IC timing: Net Sharpe 0.83
- Equal weight: Sharpe 0.05
- Key: *any* timing dramatically beats equal weight; integrated vs. trailing is marginal
- Visual: cumulative return chart

## Slide 17: Synthetic Validation — The Method Works When the Signal Exists
- Integrated model beats benchmarks on synthetic data (RMSE 0.013 vs. 0.019)
- DGP includes regime-dependent decay + crowding effect
- Real data failure implies the mechanisms are absent, not that the method is wrong

## Slide 18: Key Takeaways
1. Factor IC is structurally unstable — monitor for changepoints
2. Simple trailing IC captures most forecastable variation (Sharpe 0.83)
3. Regime and crowding features add negligible signal in S&P 500
4. The integrated model's edge is real but marginal (Sharpe 0.85 vs. 0.83)
5. Honest null results (H3, H4) are informative — simplicity is competitive

## Slide 19: Productionization Path
- Monthly pipeline: IC update → PELT → HMM → crowding → Ridge forecast
- Dashboard: factor lifecycle position, regime, crowding level, predicted IC
- PM use case: "Which factors are at risk of decaying next quarter?"
- Extensions: WRDS data, non-linear models, international universes

## Slide 20: Limitations and Future Work
- Survivorship bias (current S&P 500 list, not historical)
- Limited crowding proxies (2 of 5 planned)
- Small effective sample size (~7 independent observations for DM test)
- FF-based IC proxy limitations (extreme autocorrelation)
- Size factor proxy: log(price) instead of log(market cap) — imperfect size proxy
- Future: WRDS fundamental data, small-cap/EM extension, online BOCPD

---

## Backup Slides (for Q&A)

### B1: HMM Transition Matrix
Full 3×3 transition probabilities and state durations

### B2: AR(1) Degeneration at h=12
Price-based slope^12 ≈ 0 → collapses to unconditional mean
FF-based slope^12 ≈ 0.72 → retains IC dependence

### B3: BHY Multiple Testing Correction
c_m ≈ 5.0 for 66 tests; raw p = 0.003 → BHY p = 0.51

### B4: Bootstrap CI for Decay Rates
Wide CIs for price-based factors; better-constrained for FF-based

### B5: Correlation Risk Monitoring
Mean pairwise corr = 0.089; 1 month flagged >0.7
