"""
Demand Prediction Inference Module (Feature 3).

Provides safe loading of trained Joblib model bundles, single-step and batch forecasting
for both Baseline and Random Forest models, on-the-fly horizon adaptation when needed,
and graceful fallback when model files are missing or training data is limited.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import joblib
import numpy as np
import pandas as pd

from src.preprocess import (
    FEATURE_COLUMNS,
    aggregate_time_windows,
    chronological_split,
    engineer_features,
    load_and_validate_workload,
)
from src.train_model import (
    DEFAULT_MODEL_PATH,
    SYNTHETIC_DATA_DISCLAIMER,
    BaselineForecaster,
    InsufficientTrainingDataError,
    RandomForestDemandForecaster,
    compute_regression_metrics,
)


class ModelNotFoundError(FileNotFoundError):
    """Raised when a trained model file cannot be found on disk."""


def load_model_bundle(
    model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
) -> Dict[str, Any]:
    """
    Safely load a saved Joblib model bundle from disk.

    Raises
    ------
    ModelNotFoundError
        If the model file does not exist.
    ValueError
        If the model bundle is corrupted or missing required keys.
    """
    path = Path(model_path)
    if not path.exists():
        raise ModelNotFoundError(
            f"Trained model file not found at '{path}'. "
            "Run `python -m src.train_model` first to train and save the model."
        )
    try:
        bundle = joblib.load(path)
    except Exception as exc:
        raise ValueError(f"Failed to deserialize model bundle at '{path}': {exc}") from exc

    if not isinstance(bundle, dict) or "models_by_horizon" not in bundle:
        raise ValueError(f"Invalid model bundle structure in '{path}'.")
    return bundle


def get_or_train_horizon_forecaster(
    agg_df: pd.DataFrame,
    horizon_steps: int = 1,
    window_size: str = "1min",
    model_bundle: Optional[Dict[str, Any]] = None,
    model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
    random_state: int = 42,
) -> RandomForestDemandForecaster:
    """
    Retrieve a pre-trained RandomForestDemandForecaster for `horizon_steps` from the bundle,
    or train one causally on the training split of `agg_df` if the requested horizon or
    window_size is not cached in the bundle.
    """
    if model_bundle is None:
        try:
            model_bundle = load_model_bundle(model_path)
        except (ModelNotFoundError, ValueError):
            model_bundle = None

    if (
        model_bundle is not None
        and model_bundle.get("window_size") == window_size
        and int(horizon_steps) in model_bundle.get("models_by_horizon", {})
    ):
        return model_bundle["models_by_horizon"][int(horizon_steps)]

    # Train causally on the training split of the provided aggregated workload
    feat_df = engineer_features(
        agg_df,
        horizon_steps=horizon_steps,
        window_size=window_size,
        drop_na_target=True,
        drop_na_features=True,
    )
    train_df, _, _ = chronological_split(feat_df, 0.70, 0.15, 0.15)
    forecaster = RandomForestDemandForecaster(
        horizon_steps=horizon_steps,
        window_size=window_size,
        random_state=random_state,
    )
    forecaster.fit(train_df)
    return forecaster


def predict_workload_demand(
    workload_source: Union[str, Path, pd.DataFrame],
    horizon_steps: int = 1,
    window_size: str = "1min",
    model_type: str = "random_forest",
    model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
    include_unseen_tail: bool = True,
) -> Dict[str, Any]:
    """
    Generate demand forecasts on a workload dataset using either 'random_forest',
    'baseline_rolling_mean', 'baseline_last_value', or 'both'.

    Parameters
    ----------
    workload_source : str, Path, or pd.DataFrame
        Input workload telemetry.
    horizon_steps : int, default=1
        Number of future windows ahead to forecast (must be >= 1).
    window_size : str, default="1min"
        Time window aggregation frequency.
    model_type : str, default="random_forest"
        One of {'random_forest', 'baseline_rolling_mean', 'baseline_last_value', 'both'}.
    model_path : str or Path, default="models/rf_demand_model.joblib"
        Path to saved Joblib model bundle.
    include_unseen_tail : bool, default=True
        If True, also computes forecasts for the final `horizon_steps` windows where
        future actuals have not occurred yet.

    Returns
    -------
    dict
        Dictionary containing:
        - 'predictions_df': DataFrame with timestamps, actuals, and forecast columns
        - 'next_window_forecast': Forecast summary for the most recent observation window
        - 'metrics': Evaluation metrics (MAE, RMSE) on the chronological test split
        - 'model_used': Actual model identifier used
        - 'fallback_used': Boolean indicating whether baseline fallback was triggered
        - 'disclaimer': Academic synthetic-data disclaimer
    """
    if horizon_steps < 1:
        raise ValueError(f"horizon_steps must be >= 1, got {horizon_steps}.")
    valid_types = ("random_forest", "baseline_rolling_mean", "baseline_last_value", "both")
    if model_type not in valid_types:
        raise ValueError(f"model_type must be one of {valid_types}, got '{model_type}'.")

    raw_df = load_and_validate_workload(workload_source)
    agg_df = aggregate_time_windows(raw_df, window_size=window_size)

    # Engineer causal features including the tail rows (where target_invocations is NaN)
    full_feat_df = engineer_features(
        agg_df,
        horizon_steps=horizon_steps,
        window_size=window_size,
        drop_na_target=False,
        drop_na_features=True,
    )
    if full_feat_df.empty:
        raise InsufficientTrainingDataError(
            f"Dataset has only {len(agg_df)} aggregated windows; need at least 16 windows "
            "to compute causal 15-step lagged features."
        )

    baseline_rm = BaselineForecaster(method="rolling_mean", window=3)
    baseline_last = BaselineForecaster(method="last_value")

    pred_rm = baseline_rm.predict(full_feat_df)
    pred_last = baseline_last.predict(full_feat_df)

    fallback_used = False
    fallback_reason: Optional[str] = None
    rf_preds: Optional[np.ndarray] = None

    if model_type in ("random_forest", "both"):
        try:
            rf_model = get_or_train_horizon_forecaster(
                agg_df=agg_df,
                horizon_steps=horizon_steps,
                window_size=window_size,
                model_path=model_path,
            )
            rf_preds = rf_model.predict(full_feat_df)
        except InsufficientTrainingDataError as exc:
            fallback_used = True
            fallback_reason = str(exc)
            rf_preds = pred_rm.copy()

    out_df = full_feat_df[
        [
            "timestamp",
            "target_timestamp",
            "invocations",
            "avg_duration_ms",
            "p95_duration_ms",
            "Rolling_Std_5",
            "growth_rate_1",
            "regime",
            "target_invocations",
        ]
    ].copy()

    out_df["predicted_baseline_rolling_mean"] = np.round(pred_rm, 2)
    out_df["predicted_baseline_last_value"] = np.round(pred_last, 2)
    if rf_preds is not None:
        out_df["predicted_random_forest"] = np.round(rf_preds, 2)
    else:
        out_df["predicted_random_forest"] = np.round(pred_rm, 2)

    if model_type == "baseline_rolling_mean":
        out_df["predicted_invocations"] = out_df["predicted_baseline_rolling_mean"]
        active_model_name = "baseline_rolling_mean"
    elif model_type == "baseline_last_value":
        out_df["predicted_invocations"] = out_df["predicted_baseline_last_value"]
        active_model_name = "baseline_last_value"
    else:
        out_df["predicted_invocations"] = out_df["predicted_random_forest"]
        active_model_name = "baseline_rolling_mean (fallback)" if fallback_used else "random_forest"

    # Evaluate on held-out test split (rows where target_invocations is known)
    supervised_df = out_df.dropna(subset=["target_invocations"]).reset_index(drop=True)
    metrics_summary: Dict[str, Any] = {}
    if len(supervised_df) >= 15:
        _, _, test_df = chronological_split(supervised_df, 0.70, 0.15, 0.15)
        y_true_test = test_df["target_invocations"].to_numpy(dtype=float)
        metrics_summary = {
            "test_rows": len(test_df),
            "baseline_rolling_mean": compute_regression_metrics(
                y_true_test, test_df["predicted_baseline_rolling_mean"]
            ),
            "baseline_last_value": compute_regression_metrics(
                y_true_test, test_df["predicted_baseline_last_value"]
            ),
            "random_forest": compute_regression_metrics(
                y_true_test, test_df["predicted_random_forest"]
            ),
        }
    elif len(supervised_df) > 0:
        y_true_all = supervised_df["target_invocations"].to_numpy(dtype=float)
        metrics_summary = {
            "test_rows": len(supervised_df),
            "baseline_rolling_mean": compute_regression_metrics(
                y_true_all, supervised_df["predicted_baseline_rolling_mean"]
            ),
            "baseline_last_value": compute_regression_metrics(
                y_true_all, supervised_df["predicted_baseline_last_value"]
            ),
            "random_forest": compute_regression_metrics(
                y_true_all, supervised_df["predicted_random_forest"]
            ),
        }

    latest_row = out_df.iloc[-1]
    window_td = pd.to_timedelta(window_size) * horizon_steps
    forecast_for_ts = pd.to_datetime(latest_row["timestamp"]) + window_td

    next_window_forecast = {
        "issued_at_timestamp": str(latest_row["timestamp"]),
        "target_window_timestamp": str(forecast_for_ts),
        "horizon_steps": int(horizon_steps),
        "window_size": window_size,
        "current_invocations": float(latest_row["invocations"]),
        "current_avg_duration_ms": float(latest_row["avg_duration_ms"]),
        "rolling_std_5": float(latest_row["Rolling_Std_5"]),
        "growth_rate_1": float(latest_row["growth_rate_1"]),
        "predicted_invocations": float(latest_row["predicted_invocations"]),
        "predicted_random_forest": float(latest_row["predicted_random_forest"]),
        "predicted_baseline_rolling_mean": float(latest_row["predicted_baseline_rolling_mean"]),
        "predicted_baseline_last_value": float(latest_row["predicted_baseline_last_value"]),
    }

    if not include_unseen_tail:
        out_df = supervised_df

    return {
        "predictions_df": out_df,
        "next_window_forecast": next_window_forecast,
        "metrics": metrics_summary,
        "model_used": active_model_name,
        "fallback_used": fallback_used,
        "fallback_reason": fallback_reason,
        "disclaimer": SYNTHETIC_DATA_DISCLAIMER,
    }
