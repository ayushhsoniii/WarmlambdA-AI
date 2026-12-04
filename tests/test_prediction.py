"""
Automated tests for Baseline and Random Forest Demand Forecasting, Joblib Persistence,
and Insufficient Training Data Handling (Feature 3).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.generate_workload import generate_synthetic_workload
from src.predict_demand import (
    ModelNotFoundError,
    load_model_bundle,
    predict_workload_demand,
)
from src.preprocess import chronological_split, engineer_features
from src.train_model import (
    BaselineForecaster,
    InsufficientTrainingDataError,
    RandomForestDemandForecaster,
    train_and_evaluate_models,
)


def test_baseline_forecasters() -> None:
    df = generate_synthetic_workload(n_minutes=100, seed=21)
    feat_df = engineer_features(df, horizon_steps=1)

    rm_model = BaselineForecaster(method="rolling_mean", window=3).fit(feat_df)
    rm_preds = rm_model.predict(feat_df)
    assert len(rm_preds) == len(feat_df)
    assert np.all(rm_preds >= 0.0)
    np.testing.assert_allclose(rm_preds, feat_df["Rolling_Mean_3"].to_numpy())

    last_model = BaselineForecaster(method="last_value").fit(feat_df)
    last_preds = last_model.predict(feat_df)
    np.testing.assert_allclose(last_preds, feat_df["invocations"].to_numpy())


def test_random_forest_forecaster_and_insufficient_data() -> None:
    df = generate_synthetic_workload(n_minutes=240, seed=42)
    feat_df = engineer_features(df, horizon_steps=1)
    train_df, _, test_df = chronological_split(feat_df)

    # Insufficient training data must raise InsufficientTrainingDataError
    tiny_df = train_df.head(5)
    rf_tiny = RandomForestDemandForecaster(horizon_steps=1)
    with pytest.raises(InsufficientTrainingDataError, match="Insufficient training data"):
        rf_tiny.fit(tiny_df)

    rf = RandomForestDemandForecaster(horizon_steps=1, n_estimators=30, random_state=42)
    rf.fit(train_df)
    assert rf.is_fitted
    assert len(rf.feature_importances_) == len(rf.feature_columns)

    preds = rf.predict(test_df)
    assert len(preds) == len(test_df)
    assert np.all(np.isfinite(preds))
    assert np.all(preds >= 0.0)


def test_train_save_load_and_predict_pipeline(tmp_path: Path) -> None:
    model_file = tmp_path / "rf_model.joblib"
    meta_file = tmp_path / "meta.json"

    with pytest.raises(ModelNotFoundError):
        load_model_bundle(model_file)

    df = generate_synthetic_workload(n_minutes=360, seed=101)
    bundle = train_and_evaluate_models(
        workload_source=df,
        horizons=(1, 3),
        primary_horizon=1,
        model_output_path=model_file,
        metadata_output_path=meta_file,
    )
    assert model_file.exists()
    assert meta_file.exists()
    assert 1 in bundle["models_by_horizon"]
    assert 3 in bundle["models_by_horizon"]

    loaded = load_model_bundle(model_file)
    assert loaded["primary_horizon"] == 1

    pred_out = predict_workload_demand(
        workload_source=df,
        horizon_steps=1,
        model_type="random_forest",
        model_path=model_file,
    )
    assert not pred_out["fallback_used"]
    assert "mae" in pred_out["metrics"]["random_forest"]
    assert "rmse" in pred_out["metrics"]["random_forest"]


def test_predict_demand_graceful_fallback_on_small_dataset(tmp_path: Path) -> None:
    """When no saved model exists and dataset is too small to train RF, fallback to baseline."""
    missing_model_path = tmp_path / "nonexistent.joblib"
    small_df = generate_synthetic_workload(n_minutes=35, seed=55)

    res = predict_workload_demand(
        workload_source=small_df,
        horizon_steps=1,
        model_type="random_forest",
        model_path=missing_model_path,
    )
    assert res["fallback_used"] is True
    assert "fallback" in res["model_used"]
    assert len(res["predictions_df"]) > 0
