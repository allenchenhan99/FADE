"""
Unit tests for src/utils/data_loader.py

Tests cover:
- Path constants: PROJECT_ROOT, RAW_DIR, PROCESSED_DIR exist
- generate_synthetic_data: output shape, column names, known parameters
- Data loading helpers: verify they return correct DataFrame types
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.utils.data_loader import (
    PROJECT_ROOT,
    RAW_DIR,
    PROCESSED_DIR,
    DATA_START,
    DATA_END,
)


class TestPathConstants:
    """Verify path constants are properly configured."""

    def test_project_root_exists(self):
        assert PROJECT_ROOT.exists()

    def test_raw_dir_path(self):
        assert RAW_DIR == PROJECT_ROOT / "data" / "raw"

    def test_processed_dir_path(self):
        assert PROCESSED_DIR == PROJECT_ROOT / "data" / "processed"

    def test_data_start_format(self):
        pd.Timestamp(DATA_START)  # should not raise

    def test_data_end_format(self):
        pd.Timestamp(DATA_END)  # should not raise


class TestGenerateSyntheticData:
    """Tests for synthetic IC data generation."""

    def test_output_columns(self):
        from src.utils.data_loader import generate_synthetic_data
        df = generate_synthetic_data()
        expected_cols = {"date", "ic", "regime", "true_lambda_0", "true_lambda_1", "true_A", "true_c"}
        assert expected_cols.issubset(set(df.columns))

    def test_output_length(self):
        from src.utils.data_loader import generate_synthetic_data
        df = generate_synthetic_data()
        assert len(df) == 300

    def test_known_parameters(self):
        from src.utils.data_loader import generate_synthetic_data
        df = generate_synthetic_data()
        assert df["true_lambda_0"].iloc[0] == 0.01
        assert df["true_lambda_1"].iloc[0] == 0.05
        assert df["true_A"].iloc[0] == 0.05
        assert df["true_c"].iloc[0] == 0.01

    def test_regime_values(self):
        from src.utils.data_loader import generate_synthetic_data
        df = generate_synthetic_data()
        assert set(df["regime"].unique()) == {0, 1}

    def test_ic_range_plausible(self):
        """Synthetic IC should be roughly in [-0.1, 0.15] given A=0.05, c=0.01."""
        from src.utils.data_loader import generate_synthetic_data
        df = generate_synthetic_data()
        assert df["ic"].min() > -0.2
        assert df["ic"].max() < 0.2


class TestDataLoadingHelpers:
    """Tests for data loading functions (require data files to exist)."""

    def test_load_ff_factors(self):
        """ff_factors.parquet should exist and load correctly."""
        path = PROCESSED_DIR / "ff_factors.parquet"
        if not path.exists():
            pytest.skip("ff_factors.parquet not found (data not downloaded)")
        from src.utils.data_loader import load_ff_factors
        df = load_ff_factors()
        assert isinstance(df, pd.DataFrame)
        assert not df.empty

    def test_load_market_inputs(self):
        """market_regime_inputs.parquet should have expected columns."""
        path = PROCESSED_DIR / "market_regime_inputs.parquet"
        if not path.exists():
            pytest.skip("market_regime_inputs.parquet not found")
        from src.utils.data_loader import load_market_inputs
        df = load_market_inputs()
        assert "mkt_return" in df.columns

    def test_load_factor_scores(self):
        """factor_scores.parquet should have factor_name column."""
        path = PROCESSED_DIR / "factor_scores.parquet"
        if not path.exists():
            pytest.skip("factor_scores.parquet not found")
        from src.utils.data_loader import load_factor_scores
        df = load_factor_scores()
        assert "factor_name" in df.columns
