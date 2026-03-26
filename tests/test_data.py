"""
test_data.py — Pre-train тести: перевірка якості та структури вхідних даних.

Перевіряє data/processed/train.csv та data/processed/test.csv
після етапу prepare (DVC stage або python src/prepare.py).
"""

import os

import numpy as np
import pandas as pd
import pytest

TRAIN_PATH = os.getenv("TRAIN_PATH", "data/processed/train.csv")
TEST_PATH = os.getenv("TEST_PATH", "data/processed/test.csv")
TARGET = "Rent"


class TestTrainData:
    """Pre-train: перевірка структури та якості тренувальних даних."""

    def test_train_data_exists(self):
        assert os.path.exists(TRAIN_PATH), f"Train data not found: {TRAIN_PATH}"

    def test_test_data_exists(self):
        assert os.path.exists(TEST_PATH), f"Test data not found: {TEST_PATH}"

    def test_target_column_present(self):
        df = pd.read_csv(TRAIN_PATH)
        assert TARGET in df.columns, f"Missing target column: {TARGET}"

    def test_target_no_nulls(self):
        df = pd.read_csv(TRAIN_PATH)
        assert df[TARGET].notna().all(), "Target (Rent) contains NaN values"

    def test_target_positive(self):
        df = pd.read_csv(TRAIN_PATH)
        assert (df[TARGET] > 0).all(), "Rent must be positive"

    def test_minimum_rows_train(self):
        df = pd.read_csv(TRAIN_PATH)
        assert df.shape[0] >= 100, f"Too few training rows ({df.shape[0]})"

    def test_minimum_rows_test(self):
        df = pd.read_csv(TEST_PATH)
        assert df.shape[0] >= 50, f"Too few test rows ({df.shape[0]})"

    def test_columns_consistent(self):
        train_df = pd.read_csv(TRAIN_PATH)
        test_df = pd.read_csv(TEST_PATH)
        assert set(train_df.columns) == set(test_df.columns), (
            f"Column mismatch: train has {set(train_df.columns) - set(test_df.columns)}, "
            f"test has {set(test_df.columns) - set(train_df.columns)}"
        )

    def test_minimum_features(self):
        df = pd.read_csv(TRAIN_PATH)
        feature_cols = [c for c in df.columns if c != TARGET]
        assert len(feature_cols) >= 3, f"Too few features: {len(feature_cols)}"

    def test_no_all_null_columns(self):
        df = pd.read_csv(TRAIN_PATH)
        all_null = [c for c in df.columns if df[c].isna().all()]
        assert len(all_null) == 0, f"Columns entirely null: {all_null}"

    def test_numeric_features_finite(self):
        df = pd.read_csv(TRAIN_PATH)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            finite_ratio = np.isfinite(df[col].dropna()).mean()
            assert finite_ratio > 0.95, f"Column '{col}' has too many inf values"
