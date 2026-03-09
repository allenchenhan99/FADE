# FADE: Factor Alpha Decay Estimation

A systematic research framework for quantifying factor IC lifecycle dynamics in the S&P 500 universe (2001–2025).

> **Core question:** When does a factor's alpha decay, and can we predict it?

## Key Findings

| Hypothesis | Result |
|------------|--------|
| H1: Structural breaks exist in factor IC | **Supported** — 14–17 PELT breakpoints per factor |
| H2: Post-peak IC follows exponential decay | **Partial** — 2/4 price-based significant, R² < 0.07 |
| H3: Decay rates differ across regimes | **Not supported** — Friedman p = 0.651 |
| H4: Crowding proxies lead IC decline | **Not supported** — 0/66 Granger tests survive BHY |
| H5: Integrated model outperforms OOS | **Partial** — Net Sharpe 0.85 vs 0.83 trailing IC |

**Bottom line:** Simple trailing IC captures most forecastable variation. Regime and crowding features add marginal value at best in the S&P 500 large-cap universe.

## Factors Studied

| Factor | Type | Construction |
|--------|------|-------------|
| momentum_12_1 | Price-based | 12-month return minus 1-month return |
| short_term_rev | Price-based | Negative 1-month return |
| size_lnprice | Price-based | −log(adjusted price) |
| low_vol | Price-based | Inverse 60-day realized volatility |
| value_hml | FF proxy | Rolling 36-month mean of HML |
| quality_rmw | FF proxy | Rolling 36-month mean of RMW |
| investment_cma | FF proxy | Rolling 36-month mean of CMA |

## Project Structure

```
FADE/
├── src/
│   ├── utils/data_loader.py          # Data acquisition & factor construction
│   ├── factors/ic_calculator.py       # IC, ICIR, descriptive stats, ADF tests
│   ├── factors/crowding_proxies.py    # LS returns, Granger causality, CCF
│   ├── regime/hmm_model.py            # Gaussian HMM fit/predict/label
│   ├── regime/changepoint.py          # PELT & BOCPD changepoint detection
│   ├── decay/decay_model.py           # Exponential/linear/constant decay, bootstrap
│   └── decay/integrated_model.py      # Ridge walk-forward, DM test, factor timing
├── tests/                             # 115 unit + regression tests
├── data/{raw,processed}/              # Raw downloads & processed parquets
├── outputs/{tables,figures}/          # 23 CSV tables, 47 figures
├── Phase/Phase0–Phase7/               # Per-phase execution logs
├── REPORT.md                          # Full project report with figure descriptions
└── requirements.txt
```

**Codebase:** 4,734 lines across 7 modules | **Tests:** 115 passed, 0 failed

## Pipeline Phases

| Phase | Description |
|-------|-------------|
| 0 | Environment setup, data acquisition (~200 S&P 500 stocks, FF5, macro) |
| 1 | IC time series construction & descriptive statistics |
| 2 | HMM regime identification (K=3) & PELT changepoint detection |
| 3 | Regime-conditional exponential decay analysis & bootstrap |
| 4 | Crowding proxy construction & Granger causality tests |
| 5 | Ridge walk-forward forecasting, DM tests & factor timing strategy |
| 6 | Research report, presentation outline & productionization roadmap |
| 7 | Testing infrastructure (pytest, 115 tests, 10 shared fixtures) |

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full test suite
python -m pytest tests/ -v

# Run tests excluding regression (no data files needed)
python -m pytest tests/ -v --ignore=tests/test_regression.py

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=term-missing
```

## Selected Results

**HMM Regimes (K=3):**
Bull (50.2%, avg 27 months) | Neutral (28.8%) | Crisis (20.9%) — NBER recall 100%, precision 77%

**Factor Timing Strategy (2018–2025):**

| Strategy | Net Sharpe | Max Drawdown |
|----------|-----------|-------------|
| Integrated timing | 0.853 | −11.7% |
| Trailing IC timing | 0.825 | −10.9% |
| Equal weight | 0.052 | −16.6% |

**Feature Importance:** `ic_current` dominates all other features by 3× in permutation importance. Ridge regularization drives 42.7% of forecasts to alpha=1000 (intercept-only), independently confirming that regime/crowding features are noise.

## Documentation

- **[REPORT.md](REPORT.md)** — Comprehensive report with all phase narratives, 47 figure descriptions, and statistical results
- **Phase/Phase6/research_report.md** — Academic-style research report (~30 pages)
- **Phase/Phase6/presentation_outline.md** — 20-slide presentation outline
- **Phase/Phase6/productionization_roadmap.md** — Monthly pipeline architecture & extension roadmap

## Known Limitations

- **Survivorship bias:** Current S&P 500 constituents only (no historical membership)
- **Size proxy:** log(price) instead of log(market cap)
- **Crowding proxies:** Limited to return skewness and pairwise correlation (no WRDS fund-flow data)
- **FF proxy autocorrelation:** 36-month rolling mean creates DW ≈ 0.01, invalidating LR tests for H2 on FF-based factors

## Requirements

Python 3.10+ with: numpy, pandas, scipy, statsmodels, scikit-learn, hmmlearn, ruptures, yfinance, pandas-datareader, matplotlib, seaborn, pyarrow, pytest
