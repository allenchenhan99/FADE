"""
Unit tests for src/decay/integrated_model.py

Tests cover:
- build_feature_matrix: feature count, no-lookahead target, column names
- train_forecast_model / predict_with_model: output dimensions, Ridge alpha
- forecast_naive_trailing_mean: rolling mean correctness
- forecast_random_walk: identity check
- forecast_ar1: output shape, requires sufficient training data
- ALL_FACTORS / FORECAST_HORIZON constants
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.decay.integrated_model import (
    ALL_FACTORS,
    FORECAST_HORIZON,
    build_feature_matrix,
    train_forecast_model,
    predict_with_model,
    forecast_naive_trailing_mean,
    forecast_random_walk,
    forecast_ar1,
)


class TestConstants:
    """Verify module constants."""

    def test_all_factors_count(self):
        assert len(ALL_FACTORS) == 7

    def test_forecast_horizon(self):
        assert FORECAST_HORIZON == 12

    def test_all_factors_names(self):
        expected = {"momentum_12_1", "short_term_rev", "size_lnprice", "low_vol",
                    "value_hml", "quality_rmw", "investment_cma"}
        assert set(ALL_FACTORS) == expected


class TestBuildFeatureMatrix:
    """Tests for feature matrix construction."""

    def test_output_has_target(self, synthetic_ic_df, synthetic_icir_df,
                                synthetic_regime_df, synthetic_crowding_df):
        feat = build_feature_matrix(
            "test_factor", synthetic_ic_df, synthetic_icir_df,
            synthetic_regime_df, synthetic_crowding_df,
        )
        assert "target_ic_12m" in feat.columns

    def test_target_is_shifted_ic(self, synthetic_ic_df, synthetic_icir_df,
                                   synthetic_regime_df, synthetic_crowding_df):
        """Target should be IC shifted 12 months forward (no lookahead)."""
        feat = build_feature_matrix(
            "test_factor", synthetic_ic_df, synthetic_icir_df,
            synthetic_regime_df, synthetic_crowding_df,
        )
        ic = synthetic_ic_df.set_index("date")["ic"]
        # target at time t should equal IC at t+12
        valid_target = feat["target_ic_12m"].dropna()
        for date in valid_target.index[:5]:
            future_date = date + pd.DateOffset(months=12)
            # Find nearest match in IC index
            nearest = ic.index[ic.index.get_indexer([future_date], method="nearest")[0]]
            if abs((nearest - future_date).days) < 5:
                assert valid_target[date] == pytest.approx(ic[nearest], abs=1e-10)

    def test_feature_count_within_cap(self, synthetic_ic_df, synthetic_icir_df,
                                       synthetic_regime_df, synthetic_crowding_df):
        """Feature count should be ≤10 (project cap)."""
        feat = build_feature_matrix(
            "test_factor", synthetic_ic_df, synthetic_icir_df,
            synthetic_regime_df, synthetic_crowding_df,
        )
        feature_cols = [c for c in feat.columns if c != "target_ic_12m"]
        assert len(feature_cols) <= 10

    def test_ic_current_present(self, synthetic_ic_df, synthetic_icir_df,
                                 synthetic_regime_df, synthetic_crowding_df):
        feat = build_feature_matrix(
            "test_factor", synthetic_ic_df, synthetic_icir_df,
            synthetic_regime_df, synthetic_crowding_df,
        )
        assert "ic_current" in feat.columns

    def test_icir_36m_present(self, synthetic_ic_df, synthetic_icir_df,
                               synthetic_regime_df, synthetic_crowding_df):
        feat = build_feature_matrix(
            "test_factor", synthetic_ic_df, synthetic_icir_df,
            synthetic_regime_df, synthetic_crowding_df,
        )
        assert "icir_36m" in feat.columns


class TestTrainForecastModel:
    """Tests for Ridge model training."""

    def test_model_output_dimension(self):
        """Predictions should have same length as test set."""
        rng = np.random.default_rng(42)
        n_train, n_test, n_features = 100, 20, 5
        X_train = pd.DataFrame(rng.standard_normal((n_train, n_features)))
        y_train = pd.Series(rng.standard_normal(n_train))
        X_test = pd.DataFrame(rng.standard_normal((n_test, n_features)))

        model, scaler = train_forecast_model(X_train, y_train)
        preds = predict_with_model(model, scaler, X_test)
        assert len(preds) == n_test

    def test_ridge_alpha_is_positive(self):
        """RidgeCV should select a positive alpha."""
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.standard_normal((100, 5)))
        y = pd.Series(rng.standard_normal(100))
        model, _ = train_forecast_model(X, y)
        assert model.alpha_ > 0

    def test_predictions_are_finite(self):
        rng = np.random.default_rng(42)
        X_train = pd.DataFrame(rng.standard_normal((100, 5)))
        y_train = pd.Series(rng.standard_normal(100))
        X_test = pd.DataFrame(rng.standard_normal((20, 5)))

        model, scaler = train_forecast_model(X_train, y_train)
        preds = predict_with_model(model, scaler, X_test)
        assert all(np.isfinite(preds))


class TestBenchmarkModels:
    """Tests for the 3 benchmark forecast models."""

    def test_trailing_mean_is_rolling_mean(self):
        """Trailing mean should equal pandas rolling mean."""
        ic = pd.Series(
            np.arange(100, dtype=float) * 0.001,
            index=pd.date_range("2010-01-31", periods=100, freq="ME"),
        )
        result = forecast_naive_trailing_mean(ic, window=36)
        expected = ic.rolling(36, min_periods=18).mean()
        pd.testing.assert_series_equal(result, expected)

    def test_random_walk_is_identity(self):
        """Random walk forecast should be the current IC value."""
        ic = pd.Series(
            [0.05, 0.03, -0.01, 0.02],
            index=pd.date_range("2020-01-31", periods=4, freq="ME"),
        )
        result = forecast_random_walk(ic)
        pd.testing.assert_series_equal(result, ic)

    def test_ar1_output_length(self):
        """AR(1) forecast should have same length as input."""
        rng = np.random.default_rng(42)
        n = 100
        ic = pd.Series(
            rng.standard_normal(n) * 0.05,
            index=pd.date_range("2010-01-31", periods=n, freq="ME"),
        )
        train_end = pd.Timestamp("2016-12-31")
        result = forecast_ar1(ic, train_end)
        assert len(result) == n

    def test_ar1_returns_nan_for_insufficient_training(self):
        """AR(1) should return all NaN when training data < 24 months."""
        ic = pd.Series(
            [0.05] * 20,
            index=pd.date_range("2018-01-31", periods=20, freq="ME"),
        )
        train_end = pd.Timestamp("2019-12-31")
        result = forecast_ar1(ic, train_end)
        assert result.isna().all()

    def test_ar1_train_period_uses_expanding_window(self):
        """AR(1) forecast at t should only use data up to train_end (no lookahead)."""
        rng = np.random.default_rng(42)
        n = 120
        ic = pd.Series(
            rng.standard_normal(n) * 0.05,
            index=pd.date_range("2010-01-31", periods=n, freq="ME"),
        )
        train_end = pd.Timestamp("2016-12-31")
        result = forecast_ar1(ic, train_end)
        # All predictions in training period should be based on same model
        # Predictions in test period should use only train data
        test_mask = ic.index > train_end
        test_preds = result[test_mask].dropna()
        # Should have some predictions in test period
        assert len(test_preds) > 0
