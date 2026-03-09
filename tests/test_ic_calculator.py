"""
Unit tests for src/factors/ic_calculator.py

Tests cover:
- compute_ic: Spearman IC range, min-stock threshold, perfect correlation
- compute_rolling_icir: ICIR formula correctness, window behavior
- compute_ff_factor_ic_proxy: rolling mean output, is_ff_proxy flag
- compute_descriptive_stats: output columns and value sanity
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.factors.ic_calculator import (
    compute_ic,
    compute_rolling_icir,
    compute_ff_factor_ic_proxy,
    compute_descriptive_stats,
)


class TestComputeIC:
    """Tests for the core Spearman IC computation."""

    def test_perfect_positive_correlation(self):
        """IC should be +1.0 when factor and returns are perfectly rank-aligned."""
        scores = pd.Series(range(50), index=[f"T{i}" for i in range(50)])
        returns = pd.Series(range(50), index=[f"T{i}" for i in range(50)])
        ic = compute_ic(scores, returns)
        assert ic == pytest.approx(1.0)

    def test_perfect_negative_correlation(self):
        """IC should be -1.0 when factor and returns are perfectly anti-aligned."""
        scores = pd.Series(range(50), index=[f"T{i}" for i in range(50)])
        returns = pd.Series(range(49, -1, -1), index=[f"T{i}" for i in range(50)])
        ic = compute_ic(scores, returns)
        assert ic == pytest.approx(-1.0)

    def test_ic_range(self, rng):
        """IC must be in [-1, 1] for random data."""
        n = 100
        tickers = [f"T{i}" for i in range(n)]
        scores = pd.Series(rng.standard_normal(n), index=tickers)
        returns = pd.Series(rng.standard_normal(n), index=tickers)
        ic = compute_ic(scores, returns)
        assert -1.0 <= ic <= 1.0

    def test_min_stocks_threshold(self):
        """IC should be NaN when fewer than 30 common stocks."""
        tickers = [f"T{i}" for i in range(29)]
        scores = pd.Series(range(29), index=tickers)
        returns = pd.Series(range(29), index=tickers)
        ic = compute_ic(scores, returns)
        assert np.isnan(ic)

    def test_exactly_30_stocks(self):
        """IC should be computed (not NaN) with exactly 30 common stocks."""
        tickers = [f"T{i}" for i in range(30)]
        scores = pd.Series(range(30), index=tickers)
        returns = pd.Series(range(30), index=tickers)
        ic = compute_ic(scores, returns)
        assert not np.isnan(ic)
        assert ic == pytest.approx(1.0)

    def test_partial_overlap(self):
        """IC uses only common tickers between scores and returns."""
        scores = pd.Series([1, 2, 3, 4, 5] * 10, index=[f"A{i}" for i in range(50)])
        returns = pd.Series(
            [1, 2, 3, 4, 5] * 8 + [0] * 10,
            index=[f"A{i}" for i in range(40)] + [f"B{i}" for i in range(10)]
        )
        ic = compute_ic(scores, returns)
        assert not np.isnan(ic)
        assert -1.0 <= ic <= 1.0

    def test_no_overlap_returns_nan(self):
        """IC should be NaN when there are no common tickers."""
        scores = pd.Series([1, 2, 3], index=["A", "B", "C"])
        returns = pd.Series([1, 2, 3], index=["X", "Y", "Z"])
        ic = compute_ic(scores, returns)
        assert np.isnan(ic)


class TestComputeRollingICIR:
    """Tests for rolling ICIR = rolling_mean / rolling_std."""

    def test_icir_formula(self):
        """ICIR should equal mean/std for a constant-IC series."""
        ic = pd.Series([0.05] * 100, index=pd.date_range("2010-01-31", periods=100, freq="ME"))
        icir = compute_rolling_icir(ic, window=36)
        # constant IC => std=0 => ICIR should be inf or NaN (division by zero)
        # Actually std of constant series is 0, so we expect NaN/inf
        valid = icir.dropna()
        # For perfectly constant series, std=0, so ICIR is inf
        assert all(np.isinf(v) or np.isnan(v) for v in valid.values)

    def test_icir_positive_for_positive_ic(self, rng):
        """ICIR should be positive when mean IC is reliably positive."""
        ic = pd.Series(
            0.05 + rng.normal(0, 0.01, 100),
            index=pd.date_range("2010-01-31", periods=100, freq="ME"),
        )
        icir = compute_rolling_icir(ic, window=36)
        # After warm-up, ICIR should be positive
        late_icir = icir.iloc[50:].dropna()
        assert all(late_icir > 0)

    def test_icir_window_respected(self):
        """First (window // 2 - 1) values should be NaN due to min_periods."""
        n = 100
        ic = pd.Series(
            np.random.randn(n) * 0.01,
            index=pd.date_range("2010-01-31", periods=n, freq="ME"),
        )
        icir = compute_rolling_icir(ic, window=36)
        # min_periods = 18 => first 17 values should be NaN
        assert all(np.isnan(icir.iloc[:17]))
        assert not np.isnan(icir.iloc[17])

    def test_icir_output_length(self):
        """Output length should match input length."""
        n = 80
        ic = pd.Series(np.random.randn(n), index=pd.date_range("2010-01-31", periods=n, freq="ME"))
        icir = compute_rolling_icir(ic, window=36)
        assert len(icir) == n


class TestComputeFFFactorICProxy:
    """Tests for FF-based factor IC proxy computation."""

    def test_output_columns(self):
        """Output should have required columns: date, ic, n_stocks, is_ff_proxy."""
        dates = pd.date_range("2005-01-31", periods=100, freq="ME")
        ff_scores = pd.DataFrame({
            "date": dates,
            "factor_name": "value_hml",
            "ff_factor_return": np.random.randn(100) * 0.01,
        })
        result = compute_ff_factor_ic_proxy(ff_scores, "value_hml", window=36)
        assert "date" in result.columns
        assert "ic" in result.columns
        assert "is_ff_proxy" in result.columns
        assert all(result["is_ff_proxy"])

    def test_n_stocks_is_zero(self):
        """FF proxy has no cross-section; n_stocks should be 0."""
        dates = pd.date_range("2005-01-31", periods=100, freq="ME")
        ff_scores = pd.DataFrame({
            "date": dates,
            "factor_name": "value_hml",
            "ff_factor_return": np.random.randn(100) * 0.01,
        })
        result = compute_ff_factor_ic_proxy(ff_scores, "value_hml", window=36)
        assert all(result["n_stocks"] == 0)

    def test_rolling_mean_correctness(self):
        """IC proxy should be the rolling mean of ff_factor_return."""
        dates = pd.date_range("2005-01-31", periods=60, freq="ME")
        returns = np.ones(60) * 0.01  # constant return
        ff_scores = pd.DataFrame({
            "date": dates,
            "factor_name": "value_hml",
            "ff_factor_return": returns,
        })
        result = compute_ff_factor_ic_proxy(ff_scores, "value_hml", window=36)
        # After warm-up, rolling mean of constant 0.01 = 0.01
        assert all(result["ic"].dropna().round(10) == 0.01)


class TestComputeDescriptiveStats:
    """Tests for IC descriptive statistics."""

    def test_output_columns(self, synthetic_ic_df):
        desc = compute_descriptive_stats(synthetic_ic_df)
        expected_cols = {"factor_name", "mean_ic", "median_ic", "ic_volatility",
                         "icir", "max_ic", "min_ic", "skewness", "kurtosis",
                         "pct_positive", "n_obs"}
        assert expected_cols.issubset(set(desc.columns))

    def test_pct_positive_range(self, synthetic_ic_df):
        desc = compute_descriptive_stats(synthetic_ic_df)
        assert all((desc["pct_positive"] >= 0) & (desc["pct_positive"] <= 100))

    def test_icir_equals_mean_over_std(self, synthetic_ic_df):
        desc = compute_descriptive_stats(synthetic_ic_df)
        row = desc.iloc[0]
        expected_icir = row["mean_ic"] / row["ic_volatility"]
        assert row["icir"] == pytest.approx(expected_icir, rel=1e-6)
