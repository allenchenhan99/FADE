# Phase 0 — Data Availability Gate

> **Status: PASSED** — 7 factors confirmed (≥5 required)

## Factor Availability Audit

| Factor | Required Data | Source Available? | Fallback Available? | Decision |
|--------|--------------|-------------------|---------------------|----------|
| `momentum_12_1` | 12-month stock returns | Yes (yfinance) | N/A | **Include** — constructed from price data |
| `short_term_rev` | 1-month stock returns | Yes (yfinance) | N/A | **Include** — constructed from price data |
| `size_lnmcap` | Market cap (or proxy) | Partial (using log price as proxy) | FF SMB factor return | **Include** — log(price) proxy + FF SMB available |
| `low_vol` | 60-day realized volatility | Yes (yfinance daily prices) | N/A | **Include** — constructed from daily returns |
| `value_hml` | Individual stock valuations | No (no WRDS/Compustat) | Yes — FF HML factor return | **Include (Fallback)** — using FF HML rolling 12-month return |
| `quality_rmw` | Individual stock ROE | No (no WRDS/Compustat) | Yes — FF RMW factor return | **Include (Fallback)** — using FF RMW rolling 12-month return |
| `investment_cma` | Individual stock investment rates | No (no WRDS/Compustat) | Yes — FF CMA factor return | **Include (Fallback)** — using FF CMA rolling 12-month return |
| `value_ep` | Trailing EPS / Price | No (no fundamentals) | Partially via FF HML | **Exclude** — redundant with value_hml |
| `value_bp` | Book / Price | No (no fundamentals) | Partially via FF HML | **Exclude** — redundant with value_hml |
| `earnings_revision` | Consensus EPS estimates | No (no analyst data) | None | **Exclude** — no feasible construction |

## Summary

- **Included factors (7):** `momentum_12_1`, `short_term_rev`, `size_lnmcap`, `low_vol`, `value_hml`, `quality_rmw`, `investment_cma`
- **Excluded factors (3):** `value_ep`, `value_bp`, `earnings_revision` (no data source available)
- **Gate threshold (≥5):** **PASSED** with 7 factors

## Notes

- 4 factors are constructed from individual stock price data (cross-sectional IC computable)
- 3 factors use FF factor-mimicking portfolio returns as proxies (IC computation will use aggregate factor return, not cross-sectional rank correlation)
- For the 3 FF-based factors, IC analysis in Phase 1 will use factor return as the signal and cross-sectional stock returns for validation where possible
- Survivorship bias concern documented; robustness check planned for Phase 1 Task 9
