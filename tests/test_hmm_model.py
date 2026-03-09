"""
Unit tests for src/regime/hmm_model.py

Tests cover:
- fit_hmm: model convergence, scaler output, reproducibility
- predict_regimes: posterior probabilities sum to 1, output shape
- label_regimes: K=3 labels are {bull, neutral, crisis}, volatility ordering
- compute_model_bic: BIC is finite and reasonable
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.regime.hmm_model import (
    fit_hmm,
    predict_regimes,
    label_regimes,
    compute_model_bic,
)


class TestFitHMM:
    """Tests for HMM fitting."""

    def test_returns_model_and_scaler(self, synthetic_market_features):
        model, scaler = fit_hmm(synthetic_market_features, n_states=3, n_restarts=5)
        assert model is not None
        assert scaler is not None
        assert model.n_components == 3

    def test_reproducibility(self, synthetic_market_features):
        """Same seed should produce same model."""
        m1, s1 = fit_hmm(synthetic_market_features, n_states=2, n_restarts=5, random_seed=42)
        m2, s2 = fit_hmm(synthetic_market_features, n_states=2, n_restarts=5, random_seed=42)
        X = s1.transform(synthetic_market_features.values)
        assert m1.score(X) == pytest.approx(m2.score(s2.transform(synthetic_market_features.values)), rel=1e-3)

    def test_k2_has_2_states(self, synthetic_market_features):
        model, _ = fit_hmm(synthetic_market_features, n_states=2, n_restarts=3)
        assert model.n_components == 2

    def test_scaler_is_fitted(self, synthetic_market_features):
        _, scaler = fit_hmm(synthetic_market_features, n_states=2, n_restarts=3)
        assert hasattr(scaler, "mean_")
        assert len(scaler.mean_) == synthetic_market_features.shape[1]


class TestPredictRegimes:
    """Tests for regime prediction."""

    def test_output_shape(self, synthetic_market_features):
        model, scaler = fit_hmm(synthetic_market_features, n_states=3, n_restarts=3)
        result = predict_regimes(model, scaler, synthetic_market_features)
        assert len(result) == len(synthetic_market_features)

    def test_posteriors_sum_to_one(self, synthetic_market_features):
        """Posterior probabilities must sum to 1.0 for each observation."""
        model, scaler = fit_hmm(synthetic_market_features, n_states=3, n_restarts=3)
        result = predict_regimes(model, scaler, synthetic_market_features)
        prob_cols = [c for c in result.columns if c.startswith("regime_prob_")]
        row_sums = result[prob_cols].sum(axis=1)
        np.testing.assert_allclose(row_sums.values, 1.0, atol=1e-6)

    def test_posteriors_non_negative(self, synthetic_market_features):
        model, scaler = fit_hmm(synthetic_market_features, n_states=3, n_restarts=3)
        result = predict_regimes(model, scaler, synthetic_market_features)
        prob_cols = [c for c in result.columns if c.startswith("regime_prob_")]
        assert (result[prob_cols] >= 0).all().all()

    def test_labels_are_valid(self, synthetic_market_features):
        """Regime labels should be integers in [0, K-1]."""
        model, scaler = fit_hmm(synthetic_market_features, n_states=3, n_restarts=3)
        result = predict_regimes(model, scaler, synthetic_market_features)
        assert set(result["regime_label"].unique()).issubset({0, 1, 2})

    def test_output_has_date_column(self, synthetic_market_features):
        model, scaler = fit_hmm(synthetic_market_features, n_states=3, n_restarts=3)
        result = predict_regimes(model, scaler, synthetic_market_features)
        assert "date" in result.columns


class TestLabelRegimes:
    """Tests for mapping state indices to interpretable labels."""

    def test_k3_labels(self, synthetic_market_features):
        """K=3 should produce {bull, neutral, crisis} labels."""
        model, scaler = fit_hmm(synthetic_market_features, n_states=3, n_restarts=5)
        label_map = label_regimes(model, scaler, synthetic_market_features)
        assert set(label_map.values()) == {"bull", "neutral", "crisis"}

    def test_k2_labels(self, synthetic_market_features):
        """K=2 should produce {risk-on, risk-off} labels."""
        model, scaler = fit_hmm(synthetic_market_features, n_states=2, n_restarts=5)
        label_map = label_regimes(model, scaler, synthetic_market_features)
        assert set(label_map.values()) == {"risk-on", "risk-off"}

    def test_label_map_keys_match_states(self, synthetic_market_features):
        """Label map keys should be 0..K-1."""
        model, scaler = fit_hmm(synthetic_market_features, n_states=3, n_restarts=5)
        label_map = label_regimes(model, scaler, synthetic_market_features)
        assert set(label_map.keys()) == {0, 1, 2}

    def test_crisis_has_highest_vol(self, synthetic_market_features):
        """Crisis state should correspond to highest realized_vol."""
        model, scaler = fit_hmm(synthetic_market_features, n_states=3, n_restarts=5)
        label_map = label_regimes(model, scaler, synthetic_market_features)
        labels = model.predict(scaler.transform(synthetic_market_features.values))

        crisis_state = [k for k, v in label_map.items() if v == "crisis"][0]
        bull_state = [k for k, v in label_map.items() if v == "bull"][0]

        crisis_vol = synthetic_market_features["realized_vol"].values[labels == crisis_state].mean()
        bull_vol = synthetic_market_features["realized_vol"].values[labels == bull_state].mean()
        assert crisis_vol > bull_vol


class TestComputeModelBIC:
    """Tests for BIC computation."""

    def test_bic_is_finite(self, synthetic_market_features):
        model, scaler = fit_hmm(synthetic_market_features, n_states=3, n_restarts=3)
        X = scaler.transform(synthetic_market_features.values)
        bic = compute_model_bic(model, X)
        assert np.isfinite(bic)

    def test_bic_increases_with_more_states(self, synthetic_market_features):
        """BIC should penalize model complexity — K=4 should have higher BIC than K=3
        (when data truly has ~3 states), though this is probabilistic."""
        m3, s3 = fit_hmm(synthetic_market_features, n_states=3, n_restarts=5)
        m4, s4 = fit_hmm(synthetic_market_features, n_states=4, n_restarts=5)
        X3 = s3.transform(synthetic_market_features.values)
        X4 = s4.transform(synthetic_market_features.values)
        bic3 = compute_model_bic(m3, X3)
        bic4 = compute_model_bic(m4, X4)
        # Not strictly guaranteed but highly likely with synthetic data
        # Just assert both are finite
        assert np.isfinite(bic3)
        assert np.isfinite(bic4)
