"""
Shared fixtures and synthetic data factories for FADE unit tests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ── Synthetic IC data ────────────────────────────────────────────────────────

@pytest.fixture
def rng():
    """Reproducible random number generator."""
    return np.random.default_rng(42)


@pytest.fixture
def synthetic_ic_series(rng):
    """200-month IC series with known exponential decay + noise.

    True parameters: A=0.05, lambda=0.02, c=0.01
    IC(t) = 0.05 * exp(-0.02*t) + 0.01 + noise
    """
    n = 200
    t = np.arange(n, dtype=float)
    A, lam, c = 0.05, 0.02, 0.01
    ic = A * np.exp(-lam * t) + c + rng.normal(0, 0.005, n)
    dates = pd.date_range("2005-01-31", periods=n, freq="ME")
    return pd.Series(ic, index=dates, name="ic")


@pytest.fixture
def synthetic_factor_scores(rng):
    """Cross-sectional factor scores for 100 stocks, 60 months."""
    n_stocks = 100
    n_months = 60
    tickers = [f"STOCK_{i:03d}" for i in range(n_stocks)]
    dates = pd.date_range("2015-01-31", periods=n_months, freq="ME")

    records = []
    for date in dates:
        scores = rng.standard_normal(n_stocks)
        for i, ticker in enumerate(tickers):
            records.append({
                "ticker": ticker,
                "date": date,
                "factor_name": "test_factor",
                "factor_score": scores[i],
            })
    return pd.DataFrame(records)


@pytest.fixture
def synthetic_prices(rng):
    """Daily prices for 100 stocks, ~5 years (matching factor scores universe)."""
    n_stocks = 100
    n_days = 1260  # ~5 years trading days
    tickers = [f"STOCK_{i:03d}" for i in range(n_stocks)]
    dates = pd.bdate_range("2014-01-02", periods=n_days)

    # GBM prices starting at $50
    log_returns = rng.normal(0.0003, 0.02, (n_days, n_stocks))
    prices = 50.0 * np.exp(np.cumsum(log_returns, axis=0))
    return pd.DataFrame(prices, index=dates, columns=tickers)


@pytest.fixture
def synthetic_regime_df():
    """Regime labels DataFrame for 200 months, K=3."""
    n = 200
    dates = pd.date_range("2005-01-31", periods=n, freq="ME")
    rng = np.random.default_rng(123)

    # Simple regime pattern: mostly bull, some neutral and crisis
    labels = np.zeros(n, dtype=int)
    labels[50:80] = 1   # neutral
    labels[80:95] = 2   # crisis
    labels[130:145] = 1  # neutral
    labels[145:155] = 2  # crisis

    prob_0 = np.where(labels == 0, 0.85, np.where(labels == 1, 0.10, 0.05))
    prob_1 = np.where(labels == 1, 0.80, np.where(labels == 0, 0.10, 0.15))
    prob_2 = 1 - prob_0 - prob_1

    return pd.DataFrame({
        "date": dates,
        "regime_label": labels,
        "regime_prob_0": prob_0,
        "regime_prob_1": prob_1,
        "regime_prob_2": prob_2,
        "regime_name": pd.Categorical(labels).rename_categories({0: "bull", 1: "neutral", 2: "crisis"}),
    })


@pytest.fixture
def synthetic_market_features(rng):
    """Market features DataFrame for HMM fitting (200 months, 5 features)."""
    n = 200
    dates = pd.date_range("2005-01-31", periods=n, freq="ME")

    # Create features with regime-like structure
    regime = np.zeros(n, dtype=int)
    regime[50:80] = 1
    regime[80:95] = 2
    regime[130:145] = 1
    regime[145:155] = 2

    mkt_return = np.where(regime == 0, 0.01, np.where(regime == 1, 0.0, -0.03))
    mkt_return += rng.normal(0, 0.04, n)

    vix = np.where(regime == 0, 15, np.where(regime == 1, 22, 35))
    vix = vix + rng.normal(0, 3, n)

    realized_vol = np.where(regime == 0, 0.12, np.where(regime == 1, 0.18, 0.35))
    realized_vol += rng.normal(0, 0.03, n)
    realized_vol = np.clip(realized_vol, 0.05, 0.8)

    term_spread = rng.normal(1.5, 0.5, n)
    credit_spread = np.where(regime == 2, 3.0, 1.5) + rng.normal(0, 0.3, n)

    return pd.DataFrame({
        "mkt_return": mkt_return,
        "vix_close": vix,
        "realized_vol": realized_vol,
        "term_spread": term_spread,
        "credit_spread": credit_spread,
    }, index=dates)


@pytest.fixture
def synthetic_ic_with_changepoints(rng):
    """IC series with 2 known level shifts for changepoint testing."""
    n = 180
    dates = pd.date_range("2005-01-31", periods=n, freq="ME")

    ic = np.empty(n)
    # Segment 1: mean=0.05
    ic[:60] = 0.05 + rng.normal(0, 0.01, 60)
    # Segment 2: mean=-0.02 (big shift)
    ic[60:120] = -0.02 + rng.normal(0, 0.01, 60)
    # Segment 3: mean=0.03
    ic[120:] = 0.03 + rng.normal(0, 0.01, 60)

    return pd.Series(ic, index=dates, name="ic")


@pytest.fixture
def synthetic_crowding_df():
    """Crowding proxy DataFrame for feature matrix construction."""
    n = 200
    dates = pd.date_range("2005-01-31", periods=n, freq="ME")
    rng = np.random.default_rng(99)

    records = []
    for fname in ["test_factor", "momentum_12_1"]:
        for proxy in ["factor_return_skewness", "pairwise_return_correlation"]:
            for i, date in enumerate(dates):
                records.append({
                    "date": date,
                    "factor_name": fname,
                    "proxy_name": proxy,
                    "proxy_z": rng.standard_normal(),
                })
    return pd.DataFrame(records)


@pytest.fixture
def synthetic_ic_df(synthetic_ic_series):
    """IC DataFrame format (as returned by compute_all_ic_series)."""
    s = synthetic_ic_series
    return pd.DataFrame({
        "date": s.index,
        "factor_name": "test_factor",
        "ic": s.values,
        "n_stocks": 150,
        "horizon": 1,
        "is_ff_proxy": False,
        "metric_name": "spearman_ic",
    })


@pytest.fixture
def synthetic_icir_df(synthetic_ic_series):
    """ICIR DataFrame matching the IC series."""
    from src.factors.ic_calculator import compute_rolling_icir
    icir = compute_rolling_icir(synthetic_ic_series, window=36)
    return pd.DataFrame({
        "date": icir.index,
        "factor_name": "test_factor",
        "icir": icir.values,
    })
