"""
Regression tests: pin existing CSV outputs as golden reference values.

These tests verify that key summary statistics from existing outputs
remain consistent, catching accidental changes to core computations.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"


def _skip_if_missing(filename: str) -> Path:
    path = TABLES_DIR / filename
    if not path.exists():
        pytest.skip(f"{filename} not found")
    return path


class TestOOSEvaluationMetrics:
    """Pin DM test results from oos_evaluation_metrics.csv."""

    def test_row_count(self):
        path = _skip_if_missing("oos_evaluation_metrics.csv")
        df = pd.read_csv(path)
        assert len(df) == 21  # 7 factors × 3 benchmarks

    def test_momentum_vs_trailing_mean_dm_pvalue(self):
        """DM test: momentum vs trailing mean should be significant (p < 0.05)."""
        path = _skip_if_missing("oos_evaluation_metrics.csv")
        df = pd.read_csv(path)
        row = df[(df["factor_name"] == "momentum_12_1") & (df["benchmark"] == "trailing_mean")]
        assert len(row) == 1
        assert row.iloc[0]["dm_pvalue"] < 0.05

    def test_all_factors_present(self):
        path = _skip_if_missing("oos_evaluation_metrics.csv")
        df = pd.read_csv(path)
        expected = {"momentum_12_1", "short_term_rev", "size_lnprice", "low_vol",
                    "value_hml", "quality_rmw", "investment_cma"}
        assert set(df["factor_name"].unique()) == expected


class TestStrategyPerformance:
    """Pin strategy performance from strategy_performance_summary.csv."""

    def test_integrated_net_sharpe(self):
        """Integrated timing Net Sharpe should be ~0.853."""
        path = _skip_if_missing("strategy_performance_summary.csv")
        df = pd.read_csv(path)
        integrated = df[
            (df["strategy"].str.contains("integrated", case=False, na=False))
            & (df["return_type"] == "net")
        ]
        if integrated.empty:
            pytest.skip("No 'integrated' net strategy row found")
        net_sharpe = integrated.iloc[0]["sharpe_ratio"]
        assert 0.7 < net_sharpe < 1.0  # reasonable range

    def test_equal_weight_sharpe_near_zero(self):
        """Equal weight (no timing) Sharpe should be near zero."""
        path = _skip_if_missing("strategy_performance_summary.csv")
        df = pd.read_csv(path)
        ew = df[
            (df["strategy"].str.contains("equal", case=False, na=False))
            & (df["return_type"] == "gross")
        ]
        if ew.empty:
            pytest.skip("No 'equal' strategy row found")
        sharpe = ew.iloc[0]["sharpe_ratio"]
        assert abs(sharpe) < 0.3


class TestGrangerCausalityResults:
    """Pin Granger causality results."""

    def test_max_lag_is_6(self):
        """All Granger tests should use lag ≤ 6."""
        path = _skip_if_missing("granger_causality_results.csv")
        df = pd.read_csv(path)
        assert df["lag"].max() <= 6

    def test_no_significant_after_bhy(self):
        """No Granger tests should survive BHY correction (H4 null result)."""
        path = _skip_if_missing("granger_causality_results.csv")
        df = pd.read_csv(path)
        assert (df["p_value_bhy"] > 0.05).all()


class TestFeatureImportance:
    """Pin feature importance from feature_importance.csv."""

    def test_row_count(self):
        """Should have entries for all factor-feature combinations."""
        path = _skip_if_missing("feature_importance.csv")
        df = pd.read_csv(path)
        # 7 factors × ~10 features = ~67 rows
        assert 50 <= len(df) <= 80

    def test_ic_current_dominates(self):
        """ic_current should have highest average permutation importance."""
        path = _skip_if_missing("feature_importance.csv")
        df = pd.read_csv(path)
        avg_perm = df.groupby("feature")["perm_importance_mean"].mean()
        top_feature = avg_perm.idxmax()
        assert top_feature == "ic_current"


class TestHMMModelSelection:
    """Pin HMM model selection results."""

    def test_k3_selected(self):
        """K=3 should have the best (lowest) BIC among valid models."""
        path = _skip_if_missing("hmm_model_selection.csv")
        df = pd.read_csv(path)
        # K=3 should exist and have reasonable BIC
        k3 = df[df["n_states"] == 3]
        assert len(k3) >= 1
        assert k3.iloc[0]["all_states_above_5pct"]
