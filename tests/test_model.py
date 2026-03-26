"""
test_model.py — Post-train тести: перевірка артефактів та Quality Gate.

Перевіряє artifacts/model.pkl та artifacts/metrics.json
після етапу train + evaluate (DVC pipeline).
"""

import json
import os
import pickle

import pytest

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.pkl")
METRICS_PATH = os.getenv("METRICS_PATH", "artifacts/metrics.json")


class TestArtifacts:
    """Post-train: перевірка наявності та коректності артефактів."""

    def test_model_exists(self):
        assert os.path.exists(MODEL_PATH), f"{MODEL_PATH} not found"

    def test_metrics_exists(self):
        assert os.path.exists(METRICS_PATH), f"{METRICS_PATH} not found"

    def test_metrics_json_valid(self):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        required_keys = {"test_mae", "test_rmse", "test_r2"}
        missing = required_keys - set(metrics.keys())
        assert not missing, f"Missing metrics keys: {sorted(missing)}"

    def test_metrics_r2_range(self):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        r2 = metrics["test_r2"]
        assert -1.0 <= r2 <= 1.0, f"R2={r2} is out of expected range [-1, 1]"

    def test_metrics_mae_positive(self):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        assert metrics["test_mae"] >= 0, f"MAE should be non-negative"

    def test_metrics_rmse_positive(self):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        assert metrics["test_rmse"] >= 0, f"RMSE should be non-negative"

    def test_model_loadable(self):
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        assert hasattr(model, "predict"), "Loaded model has no predict method"

    def test_model_not_empty(self):
        size = os.path.getsize(MODEL_PATH)
        assert size > 1000, f"Model file seems too small ({size} bytes)"


class TestQualityGate:
    """Post-train: Quality Gate — порогові перевірки метрик."""

    def _load_metrics(self):
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    def test_quality_gate_r2(self):
        threshold = float(os.getenv("R2_THRESHOLD", "0.50"))
        metrics = self._load_metrics()
        r2 = float(metrics["test_r2"])
        assert r2 >= threshold, f"Quality Gate FAILED: R2={r2:.4f} < threshold={threshold:.2f}"

    def test_quality_gate_mae(self):
        threshold = float(os.getenv("MAE_THRESHOLD", "50000"))
        metrics = self._load_metrics()
        mae = float(metrics["test_mae"])
        assert mae <= threshold, f"Quality Gate FAILED: MAE={mae:.2f} > threshold={threshold:.2f}"

    def test_quality_gate_rmse(self):
        threshold = float(os.getenv("RMSE_THRESHOLD", "100000"))
        metrics = self._load_metrics()
        rmse = float(metrics["test_rmse"])
        assert rmse <= threshold, f"Quality Gate FAILED: RMSE={rmse:.2f} > threshold={threshold:.2f}"
