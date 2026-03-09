"""
Unit tests for src/decay/decay_model.py

Tests cover:
- fit_exponential_decay: parameter recovery from synthetic data, boundary detection
- fit_linear_decay: slope sign and output keys
- fit_constant_model: mu equals mean
- compare_models: all 3 models present, LR test, DW range
- bootstrap_half_life: CI contains true half-life
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.decay.decay_model import (
    fit_exponential_decay,
    fit_linear_decay,
    fit_constant_model,
    compare_models,
    bootstrap_half_life,
)


class TestFitExponentialDecay:
    """Tests for exponential decay fitting IC(t) = A*exp(-λt) + c."""

    def test_parameter_recovery(self):
        """Should recover known A, λ, c from clean synthetic data."""
        A_true, lam_true, c_true = 0.05, 0.03, 0.01
        t = np.arange(100, dtype=float)
        y = A_true * np.exp(-lam_true * t) + c_true

        fit = fit_exponential_decay(y, t)
        assert fit is not None
        assert fit["A"] == pytest.approx(A_true, abs=0.005)
        assert fit["lambda"] == pytest.approx(lam_true, abs=0.005)
        assert fit["c"] == pytest.approx(c_true, abs=0.005)

    def test_half_life_correctness(self):
        """Half-life should equal ln(2)/λ."""
        A, lam, c = 0.05, 0.05, 0.0
        t = np.arange(100, dtype=float)
        y = A * np.exp(-lam * t) + c

        fit = fit_exponential_decay(y, t)
        assert fit is not None
        expected_hl = np.log(2) / lam
        assert fit["half_life"] == pytest.approx(expected_hl, rel=0.05)

    def test_r_squared_range(self, synthetic_ic_series):
        """R² should be in [0, 1] for reasonable data."""
        t = np.arange(len(synthetic_ic_series), dtype=float)
        fit = fit_exponential_decay(synthetic_ic_series.values, t)
        assert fit is not None
        assert 0.0 <= fit["r_squared"] <= 1.0

    def test_boundary_hit_detection(self):
        """Should flag boundary_hit when parameters hit bounds."""
        # Create data that pushes A to the boundary
        t = np.arange(50, dtype=float)
        y = 3.0 * np.exp(-0.01 * t) + 0.5  # A=3 exceeds _BOUND_A=2.0
        fit = fit_exponential_decay(y, t)
        if fit is not None:
            assert fit["boundary_hit"] is True

    def test_returns_none_for_insufficient_data(self):
        """Should return None for fewer than 6 points."""
        y = np.array([0.1, 0.08, 0.06, 0.04, 0.02])
        fit = fit_exponential_decay(y)
        assert fit is None

    def test_handles_nan_values(self):
        """Should handle NaN values in input."""
        t = np.arange(50, dtype=float)
        y = 0.05 * np.exp(-0.02 * t) + 0.01
        y[10] = np.nan
        y[20] = np.nan
        fit = fit_exponential_decay(y, t)
        assert fit is not None
        assert fit["n_obs"] == 48  # 50 - 2 NaN

    def test_output_keys(self):
        """Output dict should contain all expected keys."""
        t = np.arange(100, dtype=float)
        y = 0.05 * np.exp(-0.02 * t) + 0.01
        fit = fit_exponential_decay(y, t)
        assert fit is not None
        expected = {"model", "A", "lambda", "c", "half_life", "r_squared",
                    "aic", "bic", "log_likelihood", "residuals", "n_obs", "boundary_hit"}
        assert expected.issubset(set(fit.keys()))


class TestFitLinearDecay:
    """Tests for linear decay model IC(t) = a + βt."""

    def test_negative_slope_for_declining_ic(self):
        """Declining data should produce negative slope."""
        t = np.arange(50, dtype=float)
        y = 0.1 - 0.001 * t
        fit = fit_linear_decay(y, t)
        assert fit is not None
        assert fit["beta"] < 0

    def test_positive_slope_for_rising_ic(self):
        t = np.arange(50, dtype=float)
        y = 0.01 + 0.001 * t
        fit = fit_linear_decay(y, t)
        assert fit is not None
        assert fit["beta"] > 0

    def test_returns_none_for_insufficient_data(self):
        y = np.array([0.1, 0.08, 0.06])
        fit = fit_linear_decay(y)
        assert fit is None

    def test_output_keys(self):
        t = np.arange(50, dtype=float)
        y = 0.1 - 0.001 * t + np.random.randn(50) * 0.001
        fit = fit_linear_decay(y, t)
        assert fit is not None
        expected = {"model", "a", "beta", "r_squared", "slope_pvalue", "aic", "bic"}
        assert expected.issubset(set(fit.keys()))


class TestFitConstantModel:
    """Tests for constant model IC(t) = μ."""

    def test_mu_equals_mean(self):
        y = np.array([0.05, 0.04, 0.06, 0.05, 0.04])
        fit = fit_constant_model(y)
        assert fit is not None
        assert fit["mu"] == pytest.approx(np.mean(y))

    def test_r_squared_is_zero(self):
        y = np.random.randn(50)
        fit = fit_constant_model(y)
        assert fit is not None
        assert fit["r_squared"] == 0.0

    def test_returns_none_for_single_point(self):
        y = np.array([0.05])
        fit = fit_constant_model(y)
        assert fit is None


class TestCompareModels:
    """Tests for model comparison (all 3 models + LR test + DW)."""

    def test_all_three_models_present(self):
        t = np.arange(100, dtype=float)
        y = 0.05 * np.exp(-0.02 * t) + 0.01 + np.random.randn(100) * 0.005
        df = compare_models(y, t)
        assert set(df["model"].values) == {"exponential", "linear", "constant"}

    def test_lr_test_present(self):
        """LR test statistic and p-value should be computed for exponential."""
        t = np.arange(100, dtype=float)
        y = 0.05 * np.exp(-0.02 * t) + 0.01
        df = compare_models(y, t)
        exp_row = df[df["model"] == "exponential"]
        assert "lr_stat_vs_constant" in exp_row.columns
        assert "lr_pvalue_vs_constant" in exp_row.columns
        assert not np.isnan(exp_row["lr_stat_vs_constant"].values[0])

    def test_durbin_watson_range(self):
        """Durbin-Watson statistic should be in [0, 4]."""
        t = np.arange(100, dtype=float)
        y = 0.05 * np.exp(-0.02 * t) + 0.01 + np.random.randn(100) * 0.005
        df = compare_models(y, t)
        exp_row = df[df["model"] == "exponential"]
        dw = exp_row["durbin_watson"].values[0]
        assert 0 <= dw <= 4

    def test_exponential_has_lower_aic_for_decay_data(self):
        """For true decay data, exponential should have lower AIC than constant."""
        t = np.arange(100, dtype=float)
        y = 0.1 * np.exp(-0.05 * t) + 0.01
        df = compare_models(y, t)
        aic_exp = df.loc[df["model"] == "exponential", "aic"].values[0]
        aic_const = df.loc[df["model"] == "constant", "aic"].values[0]
        assert aic_exp < aic_const


class TestBootstrapHalfLife:
    """Tests for block bootstrap confidence intervals."""

    def test_ci_contains_true_halflife(self):
        """95% CI should contain the true half-life for clean data."""
        A, lam, c = 0.05, 0.03, 0.01
        t = np.arange(100, dtype=float)
        rng = np.random.default_rng(42)
        y = A * np.exp(-lam * t) + c + rng.normal(0, 0.003, 100)

        result = bootstrap_half_life(y, t, n_bootstrap=500, block_length=6, rng_seed=42)
        assert result is not None
        true_hl = np.log(2) / lam
        assert result["ci_lower"] <= true_hl <= result["ci_upper"]

    def test_returns_none_for_short_series(self):
        y = np.random.randn(10)
        result = bootstrap_half_life(y, n_bootstrap=100)
        assert result is None

    def test_n_successful_plus_filtered_equals_n_bootstrap(self):
        """Successful + filtered iterations should equal total bootstrap count."""
        t = np.arange(100, dtype=float)
        y = 0.05 * np.exp(-0.02 * t) + 0.01 + np.random.randn(100) * 0.005
        result = bootstrap_half_life(y, t, n_bootstrap=200, rng_seed=42)
        if result is not None:
            assert result["n_successful"] + result["n_filtered"] == result["n_bootstrap"]

    def test_half_life_samples_length(self):
        t = np.arange(100, dtype=float)
        y = 0.05 * np.exp(-0.02 * t) + 0.01
        result = bootstrap_half_life(y, t, n_bootstrap=100, rng_seed=42)
        if result is not None:
            assert len(result["half_life_samples"]) == result["n_successful"]
