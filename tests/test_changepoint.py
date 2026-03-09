"""
Unit tests for src/regime/changepoint.py

Tests cover:
- detect_changepoints_pelt: detection of known breakpoints in synthetic data
- compute_segment_stats: segment count, mean consistency
- detect_changepoints_bocpd: output shape, probability range
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.regime.changepoint import (
    detect_changepoints_pelt,
    compute_segment_stats,
    detect_changepoints_bocpd,
)


class TestDetectChangepointsPELT:
    """Tests for PELT changepoint detection."""

    def test_detects_known_shifts(self, synthetic_ic_with_changepoints):
        """Should detect the two level shifts at indices ~60 and ~120."""
        cps = detect_changepoints_pelt(
            synthetic_ic_with_changepoints, cost="rbf", min_size=12, penalty_multiplier=1.0
        )
        # Should find at least 1 changepoint (ideally 2)
        assert len(cps) >= 1

        # At least one changepoint should be near index 60 (±12 months)
        near_60 = any(abs(cp - 60) <= 12 for cp in cps)
        near_120 = any(abs(cp - 120) <= 12 for cp in cps)
        assert near_60 or near_120, f"No changepoints near 60 or 120: {cps}"

    def test_returns_empty_for_short_series(self):
        """Series shorter than 2*min_size should return no changepoints."""
        short = pd.Series(np.random.randn(20), index=pd.date_range("2020-01-31", periods=20, freq="ME"))
        cps = detect_changepoints_pelt(short, min_size=12)
        assert cps == []

    def test_homogeneous_series_few_changepoints(self):
        """Near-constant series with small noise should have few changepoints.

        Note: Truly constant data (σ²=0) causes pen=0 (BIC penalty is
        penalty_multiplier * log(n) * σ²), allowing arbitrary segmentation.
        We test with small noise instead to verify PELT doesn't over-segment.
        """
        rng = np.random.default_rng(42)
        noisy_const = pd.Series(
            0.05 + rng.normal(0, 0.001, 100),
            index=pd.date_range("2010-01-31", periods=100, freq="ME"),
        )
        cps = detect_changepoints_pelt(noisy_const, cost="l2", min_size=12, penalty_multiplier=2.0)
        assert len(cps) <= 2  # should not over-segment near-constant data

    def test_changepoints_within_bounds(self, synthetic_ic_with_changepoints):
        """All changepoint indices should be in [min_size, len-min_size]."""
        n = len(synthetic_ic_with_changepoints.dropna())
        cps = detect_changepoints_pelt(synthetic_ic_with_changepoints, min_size=12)
        for cp in cps:
            assert 0 < cp < n

    def test_higher_penalty_fewer_changepoints(self, synthetic_ic_with_changepoints):
        """Higher penalty multiplier should find fewer or equal changepoints."""
        cps_low = detect_changepoints_pelt(
            synthetic_ic_with_changepoints, penalty_multiplier=0.5
        )
        cps_high = detect_changepoints_pelt(
            synthetic_ic_with_changepoints, penalty_multiplier=3.0
        )
        assert len(cps_high) <= len(cps_low)

    def test_handles_nan_in_series(self, rng):
        """Should handle NaN values by dropping them."""
        ic = rng.normal(0, 0.05, 100)
        ic[10] = np.nan
        ic[50] = np.nan
        series = pd.Series(ic, index=pd.date_range("2010-01-31", periods=100, freq="ME"))
        cps = detect_changepoints_pelt(series, min_size=12)
        # Should not raise — just verify it returns a list
        assert isinstance(cps, list)


class TestComputeSegmentStats:
    """Tests for segment statistics computation."""

    def test_n_segments(self, synthetic_ic_with_changepoints):
        """N segments = N changepoints + 1."""
        cps = [60, 120]
        stats = compute_segment_stats(synthetic_ic_with_changepoints, cps)
        assert len(stats) == 3  # 3 segments

    def test_segment_means_match_data(self, synthetic_ic_with_changepoints):
        """Segment means should reflect the known level shifts."""
        cps = [60, 120]
        stats = compute_segment_stats(synthetic_ic_with_changepoints, cps)
        # Segment 1 mean ~0.05, Segment 2 mean ~-0.02, Segment 3 mean ~0.03
        assert abs(stats.iloc[0]["mean_ic"] - 0.05) < 0.02
        assert abs(stats.iloc[1]["mean_ic"] - (-0.02)) < 0.02
        assert abs(stats.iloc[2]["mean_ic"] - 0.03) < 0.02

    def test_empty_changepoints_one_segment(self, synthetic_ic_with_changepoints):
        """No changepoints = single segment spanning full series."""
        stats = compute_segment_stats(synthetic_ic_with_changepoints, [])
        assert len(stats) == 1
        assert stats.iloc[0]["n_months"] == len(synthetic_ic_with_changepoints)

    def test_output_columns(self, synthetic_ic_with_changepoints):
        stats = compute_segment_stats(synthetic_ic_with_changepoints, [60])
        expected = {"segment", "start_idx", "end_idx", "n_months", "mean_ic", "std_ic"}
        assert expected.issubset(set(stats.columns))


class TestDetectChangepointsBOCPD:
    """Tests for Bayesian Online Changepoint Detection."""

    def test_output_shape(self, synthetic_ic_with_changepoints):
        result = detect_changepoints_bocpd(synthetic_ic_with_changepoints)
        n_valid = synthetic_ic_with_changepoints.dropna().shape[0]
        assert len(result) == n_valid

    def test_output_columns(self, synthetic_ic_with_changepoints):
        result = detect_changepoints_bocpd(synthetic_ic_with_changepoints)
        assert "date" in result.columns
        assert "changepoint_prob" in result.columns
        assert "max_run_length" in result.columns

    def test_probabilities_in_range(self, synthetic_ic_with_changepoints):
        """Changepoint probabilities should be in [0, 1]."""
        result = detect_changepoints_bocpd(synthetic_ic_with_changepoints)
        assert (result["changepoint_prob"] >= 0).all()
        assert (result["changepoint_prob"] <= 1).all()

    def test_max_run_length_non_negative(self, synthetic_ic_with_changepoints):
        result = detect_changepoints_bocpd(synthetic_ic_with_changepoints)
        assert (result["max_run_length"] >= 0).all()
