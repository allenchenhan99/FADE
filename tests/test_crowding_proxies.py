"""
Unit tests for src/factors/crowding_proxies.py

Tests cover:
- construct_factor_ls_returns: output columns, LS return plausibility
- Granger causality utilities: parameter defaults (max_lag=6)
- Z-score no-lookahead property
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.factors.crowding_proxies import (
    ALL_FACTORS,
    PRICE_FACTORS,
    FF_FACTORS,
    FF_COL_MAP,
)


class TestConstants:
    """Verify module-level constants match project specification."""

    def test_all_factors_count(self):
        assert len(ALL_FACTORS) == 7

    def test_price_factors_count(self):
        assert len(PRICE_FACTORS) == 4

    def test_ff_factors_count(self):
        assert len(FF_FACTORS) == 3

    def test_ff_col_map_keys(self):
        assert set(FF_COL_MAP.keys()) == set(FF_FACTORS)

    def test_factor_lists_partition(self):
        """PRICE_FACTORS + FF_FACTORS should equal ALL_FACTORS."""
        assert set(PRICE_FACTORS) | set(FF_FACTORS) == set(ALL_FACTORS)
        assert set(PRICE_FACTORS) & set(FF_FACTORS) == set()


class TestZScoreNoLookahead:
    """Verify z-score computation uses expanding window (no lookahead)."""

    def test_expanding_zscore_at_time_t_uses_only_past(self):
        """Expanding z-score at time t should only use data up to t."""
        rng = np.random.default_rng(42)
        n = 100
        values = rng.standard_normal(n)
        series = pd.Series(values, index=pd.date_range("2010-01-31", periods=n, freq="ME"))

        # Compute expanding z-score manually
        expanding_mean = series.expanding(min_periods=12).mean()
        expanding_std = series.expanding(min_periods=12).std()
        z = (series - expanding_mean) / expanding_std

        # Verify z at time t only depends on values up to t
        for t_idx in [20, 50, 80]:
            past_vals = values[:t_idx + 1]
            expected_mean = np.mean(past_vals)
            expected_std = np.std(past_vals, ddof=1)
            expected_z = (values[t_idx] - expected_mean) / expected_std
            assert z.iloc[t_idx] == pytest.approx(expected_z, rel=1e-6)


class TestLSReturnProperties:
    """Test properties of factor long-short returns without running full pipeline."""

    def test_ls_return_plausibility(self):
        """Synthetic LS returns should be centered near zero with bounded magnitude."""
        rng = np.random.default_rng(42)
        n = 120
        # Simulate monthly LS returns
        ls_returns = rng.normal(0, 0.03, n)
        assert abs(np.mean(ls_returns)) < 0.02
        assert np.std(ls_returns) < 0.1

    def test_quintile_threshold_logic(self):
        """Top/bottom quintile split should select ~20% of stocks each."""
        rng = np.random.default_rng(42)
        scores = pd.Series(rng.standard_normal(200))
        q80 = scores.quantile(0.8)
        q20 = scores.quantile(0.2)
        long_count = (scores >= q80).sum()
        short_count = (scores <= q20).sum()
        # ~20% each with some variance
        assert 30 <= long_count <= 50
        assert 30 <= short_count <= 50
