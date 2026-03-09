# Phase 0 — Data Quality Report

## Dataset Summary

| Dataset | Shape | Date Range | Missing % | Notes |
|---------|-------|------------|-----------|-------|
| `ff_factors.parquet` | (313, 7) | 2000-01 to 2026-01 | None | FF5 + Momentum, monthly |
| `equity_prices.parquet` | (6538, 199) | 2000-01-03 to 2025-12-30 | 45 tickers have partial history | Daily adjusted close; 1 ticker (FI) failed download |
| `factor_scores.parquet` | (171,634, 5) | ~2001-01 to 2025-12 | None | 4 factors × 199 tickers; cross-sectional z-scored |
| `ff_factor_scores.parquet` | (903, 3) | ~2001-01 to 2026-01 | None | 3 FF-based factors (value_hml, quality_rmw, investment_cma) |
| `market_regime_inputs.parquet` | (311, 5) | 2000-02 to 2025-12 | None | Monthly: mkt_return, vix_close, term_spread, credit_spread, realized_vol |
| `synthetic_ic.parquet` | (300, 7) | 25 years synthetic | None | Known decay params: λ₀=0.01, λ₁=0.05, A=0.05, c=0.01 |
| `vix_daily.csv` | (6538, 1) | 2000-01-03 to 2025-12-30 | None | VIX daily close |
| `macro_daily.csv` | (314, 6) | 2000-01 to 2026-02 | None | GS10, GS2, BAA, AAA, term_spread, credit_spread (monthly from FRED) |

## Equity Price Coverage

- **Total tickers attempted:** 200 (from hardcoded S&P 500 representative list)
- **Successfully downloaded:** 199 (FI failed — possibly delisted/renamed)
- **Tickers with >50% missing data (IPO after 2012):** GEHC, CARR, OTIS, KEYS, PYPL, NOW, HLT, PANW, META, PSX, IQV, etc.
- **Full history tickers (2000-2025):** ~154 tickers

## Factor Score Coverage

| Factor | Source | Months Available | Avg Stocks/Month |
|--------|--------|------------------|-------------------|
| `momentum_12_1` | Price-based (12mo - 1mo return) | ~287 | ~155 |
| `short_term_rev` | Price-based (-1mo return) | ~287 | ~155 |
| `size_lnmcap` | Price proxy (log price, inverted) | ~287 | ~155 |
| `low_vol` | Price-based (inverse 60d realized vol) | ~287 | ~155 |
| `value_hml` | FF HML factor return (rolling 12mo) | 301 | N/A (aggregate) |
| `quality_rmw` | FF RMW factor return (rolling 12mo) | 301 | N/A (aggregate) |
| `investment_cma` | FF CMA factor return (rolling 12mo) | 301 | N/A (aggregate) |

## Known Limitations

1. **Survivorship bias:** Using current S&P 500 constituents. Stocks that were removed from the index are not included. This biases IC estimates upward. Robustness check planned in Phase 1 Task 9 using FF 25 size/value portfolios.
2. **Size proxy:** Using log(price) instead of log(market_cap) due to lack of shares outstanding data. This is a rough approximation.
3. **No fundamental data:** Cannot construct `value_ep`, `value_bp`, `quality_roe`, `earnings_revision` from individual stock fundamentals. Using FF factor returns as proxies instead.
4. **Minimum stock threshold:** Reduced from 200 to 100 per cross-section due to universe size.
