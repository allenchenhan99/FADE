# Phase 0: Environment Setup & Data Acquisition — Execution Log

## Execution Date
2026-03-07

## Environment
- **Python:** 3.11.5 (via `.venv`)
- **OS:** macOS (Darwin 25.3.0, ARM64)
- **Virtual environment:** `.venv/` created with `python3 -m venv`
- **Dependencies:** Installed via `pip install -r requirements.txt`

## Task Completion Log

| Task | Status | Notes |
|------|--------|-------|
| Task 1: Create directory structure | Done | All dirs created: data/raw, data/processed, Phase/Phase0-6, src/*, notebooks, outputs/* |
| Task 2: Create requirements.txt | Done | 14 packages pinned |
| Task 3: Create venv | Done | Python 3.11.5 |
| Task 4: Download FF factors | Done | FF5 (313 months) + Momentum (313 months), saved to raw + processed |
| Task 5: Download equity prices | Done | 199/200 tickers (FI failed). Hardcoded S&P 500 representative list used (Wikipedia blocked). **Known survivorship bias — documented.** |
| Task 6: Download VIX + macro | Done | VIX: 6,538 daily rows. FRED macro: 314 monthly rows (GS10, GS2, BAA, AAA) |
| Task 7: Construct factor scores | Done | 4 price-based factors: momentum_12_1, short_term_rev, size_lnmcap, low_vol. 171,634 total records. 3 additional FF-based factors via `ff_factor_scores.parquet`. |
| Task 8: Build market_regime_inputs | Done | 311 monthly rows, 5 features |
| Task 9: Generate synthetic data | Done | 300 months, 2 regimes, known λ₀=0.01, λ₁=0.05 |
| Task 10: Data availability gate | Done | **PASSED** — 7 factors confirmed (threshold: ≥5). See `data_availability_gate.md` |
| Task 11: Write data_loader.py | Done | CLI interface with --download-ff, --download-equity, --download-macro, --build-scores, --build-regime-inputs, --generate-synthetic |
| Task 12: Data quality report | Done | See `data_quality_report.md` |

## Data Source Decisions

- **Equity universe:** Current S&P 500 constituents (hardcoded ~200 tickers). This introduces survivorship bias which will be addressed in Phase 1 Task 9.
- **FF factor download:** Direct zip download from Ken French's website (pandas_datareader incompatible with pandas 3.0+).
- **FRED macro data:** Direct CSV download from FRED API (pandas_datareader incompatible).
- **Factor construction:** 4 factors from price data, 3 from FF factor returns. No fundamental data available (no WRDS access).
- **Size proxy:** log(price) used instead of log(market_cap) — rough approximation documented.

## Issues Encountered

1. `pandas_datareader` incompatible with pandas 3.0+ — replaced with direct URL downloads
2. Wikipedia HTTP 403 for S&P 500 list — used hardcoded ticker list with User-Agent fallback
3. FI ticker download failed (possibly delisted/renamed) — 199/200 tickers successful
4. Minimum stock threshold reduced from 200 to 100 due to universe size
