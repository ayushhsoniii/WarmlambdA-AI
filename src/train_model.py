"""
Demand Forecasting Model Training Pipeline (Feature 3).

Implements:
1. BaselineForecaster (rolling average or last observation / naive persistence).
2. RandomForestDemandForecaster (Scikit-learn RandomForestRegressor trained on causal features).
3. Joblib serialization and deserialization with metadata.
4. Graceful handling of insufficient training data.
5. Evaluation metrics (MAE, RMSE) on held-out validation and test splits.

NOTE ON ACADEMIC / SYNTHETIC EVALUATION:
Performance metrics measured on synthetic workload telemetry demonstrate pipeline
mechanics and relative regime behavior, and do NOT prove accuracy on real production
cloud workloads.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.preprocess import (
    FEATURE_COLUMNS,
    aggregate_time_windows,
    chronological_split,
    engineer_features,
    load_and_validate_workload,
)


MIN_TRAINING_ROWS = 25
DEFAULT_MODEL_PATH = Path("models/rf_demand_model.joblib")
DEFAULT_METADATA_PATH = Path("models/model_metadata.json")
SYNTHETIC_DATA_DISCLAIMER = (
    "Synthetic-data forecast metrics reflect controlled experimental regimes and do not "
    "prove generalization or accuracy on real production serverless workloads."
)


class InsufficientTrainingDataError(ValueError):
    """Raised when a dataset does not contain enough valid rows to train the ML model."""


def compute_regression_metrics(
    y_true: Union[np.ndarray, pd.Series, Sequence[float]],
    y_pred: Union[np.ndarray, pd.Series, Sequence[float]],
) -> Dict[str, float]:
    """
    Compute Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE).
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    if len(yt) == 0 or len(yt) != len(yp):
        raise ValueError("y_true and y_pred must be non-empty and have matching lengths.")
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))
    return {"mae": round(mae, 4), "rmse": round(rmse, 4)}


class BaselineForecaster:
    """
    Simple heuristic demand forecaster for serverless invocation counts.

    Supports two strategies using only information available at prediction time t:
    - 'rolling_mean': Mean of recent observations up to time t (uses 'Rolling_Mean_3' or 'Rolling_Mean_5').
    - 'last_value': Naive persistence forecast (`invocations` at time t).
    """

    def __init__(self, method: str = "rolling_mean", window: int = 3) -> None:
        if method not in ("rolling_mean", "last_value"):
            raise ValueError("Baseline method must be 'rolling_mean' or 'last_value'.")
        if window < 1:
            raise ValueError("Baseline rolling window must be >= 1.")
        self.method = method
        self.window = window

    def fit(self, df: pd.DataFrame) -> "BaselineForecaster":
        """No-op fit for API compatibility with estimator interfaces."""
        if df is None or len(df) == 0:
            raise InsufficientTrainingDataError("Cannot fit BaselineForecaster on empty data.")
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Produce non-negative invocation forecasts for each row in `df`.
        """
        if df is None or len(df) == 0:
            raise ValueError("Cannot predict on an empty DataFrame.")

        if self.method == "last_value":
            if "invocations" not in df.columns:
                raise ValueError("DataFrame must contain 'invocations' column for last_value baseline.")
            preds = df["invocations"].to_numpy(dtype=float)
        else:
            col_name = f"Rolling_Mean_{self.window}"
            if col_name in df.columns:
                preds = df[col_name].to_numpy(dtype=float)
            elif "Rolling_Mean_3" in df.columns and self.window <= 3:
                preds = df["Rolling_Mean_3"].to_numpy(dtype=float)
            elif "Rolling_Mean_5" in df.columns:
                preds = df["Rolling_Mean_5"].to_numpy(dtype=float)
            elif "invocations" in df.columns:
                preds = (
                    df["invocations"]
                    .astype(float)
                    .rolling(window=self.window, min_periods=1)
                    .mean()
                    .to_numpy(dtype=float)
                )
            else:
                raise ValueError("DataFrame lacks rolling mean or 'invocations' columns.")

        return np.maximum(0.0, np.nan_to_num(preds, nan=0.0, posinf=0.0, neginf=0.0))


class RandomForestDemandForecaster:
    """
    Random Forest regressor wrapper for serverless demand forecasting.
    """

    def __init__(
        self,
        horizon_steps: int = 1,
        window_size: str = "1min",
        n_estimators: int = 120,
        max_depth: int = 12,
        min_samples_leaf: int = 3,
        random_state: int = 42,
        feature_columns: Optional[List[str]] = None,
    ) -> None:
        if horizon_steps < 1:
            raise ValueError("horizon_steps must be >= 1.")
        self.horizon_steps = horizon_steps
        self.window_size = window_size
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.feature_columns = list(feature_columns) if feature_columns else list(FEATURE_COLUMNS)
        self.model = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.is_fitted: bool = False
        self.training_rows: int = 0
        self.feature_importances_: Dict[str, float] = {}

    def fit(self, train_df: pd.DataFrame) -> "RandomForestDemandForecaster":
        """
        Train the RandomForestRegressor on causal features and future demand target.
        """
        if train_df is None or len(train_df) < MIN_TRAINING_ROWS:
            actual_rows = 0 if train_df is None else len(train_df)
            raise InsufficientTrainingDataError(
                f"Insufficient training data: got {actual_rows} valid feature rows, "
                f"minimum required is {MIN_TRAINING_ROWS}."
            )

        missing = [c for c in self.feature_columns if c not in train_df.columns]
        if missing:
            raise ValueError(f"Training DataFrame is missing required feature columns: {missing}")
        if "target_invocations" not in train_df.columns:
            raise ValueError("Training DataFrame is missing 'target_invocations' column.")

        X = train_df[self.feature_columns].to_numpy(dtype=float)
        y = train_df["target_invocations"].to_numpy(dtype=float)

        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("Training features or targets contain NaN or infinite values.")

        self.model.fit(X, y)
        self.is_fitted = True
        self.training_rows = len(train_df)
        importances = self.model.feature_importances_
        self.feature_importances_ = {
            col: round(float(imp), 5)
            for col, imp in sorted(
                zip(self.feature_columns, importances), key=lambda item: item[1], reverse=True
            )
        }
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Generate non-negative demand predictions for each row in `df`.
        """
        if not self.is_fitted:
            raise RuntimeError("RandomForestDemandForecaster must be fitted before calling predict().")
        if df is None or len(df) == 0:
            raise ValueError("Cannot predict on an empty DataFrame.")

        missing = [c for c in self.feature_columns if c not in df.columns]
        if missing:
            raise ValueError(f"Input DataFrame is missing required feature columns: {missing}")

        X = df[self.feature_columns].to_numpy(dtype=float)
        if not np.all(np.isfinite(X)):
            raise ValueError("Input features contain NaN or infinite values.")

        raw_preds = self.model.predict(X)
        return np.maximum(0.0, np.asarray(raw_preds, dtype=float))


def train_and_evaluate_models(
    workload_source: Union[str, Path, pd.DataFrame] = "data/workload.csv",
    window_size: str = "1min",
    horizons: Sequence[int] = (1, 3, 5, 10),
    primary_horizon: int = 1,
    random_state: int = 42,
    model_output_path: Optional[Union[str, Path]] = DEFAULT_MODEL_PATH,
    metadata_output_path: Optional[Union[str, Path]] = DEFAULT_METADATA_PATH,
) -> Dict[str, Any]:
    """
    Train Baseline and Random Forest demand forecasters across configured horizons,
    evaluate on held-out chronological validation and test splits, and save bundle via Joblib.
    """
    raw_df = load_and_validate_workload(workload_source)
    agg_df = aggregate_time_windows(raw_df, window_size=window_size)

    if len(agg_df) < MIN_TRAINING_ROWS + 25:
        raise InsufficientTrainingDataError(
            f"Aggregated dataset has {len(agg_df)} windows, which is insufficient to build "
            f"lagged features and split into train/val/test sets (need at least {MIN_TRAINING_ROWS + 25})."
        )

    unique_horizons = sorted(set(int(h) for h in horizons) | {int(primary_horizon)})
    models_by_horizon: Dict[int, RandomForestDemandForecaster] = {}
    baselines_by_horizon: Dict[int, BaselineForecaster] = {}
    metrics_by_horizon: Dict[int, Dict[str, Any]] = {}

    for h in unique_horizons:
        feat_df = engineer_features(
            agg_df,
            horizon_steps=h,
            window_size=window_size,
            drop_na_target=True,
            drop_na_features=True,
        )
        train_df, val_df, test_df = chronological_split(feat_df, 0.70, 0.15, 0.15)

        if len(train_df) < MIN_TRAINING_ROWS:
            raise InsufficientTrainingDataError(
                f"Training split for horizon={h} has only {len(train_df)} rows (min {MIN_TRAINING_ROWS})."
            )

        baseline_rm = BaselineForecaster(method="rolling_mean", window=3).fit(train_df)
        baseline_last = BaselineForecaster(method="last_value").fit(train_df)
        rf_forecaster = RandomForestDemandForecaster(
            horizon_steps=h,
            window_size=window_size,
            random_state=random_state,
        ).fit(train_df)

        y_val = val_df["target_invocations"].to_numpy(dtype=float)
        y_test = test_df["target_invocations"].to_numpy(dtype=float)

        val_rm_metrics = compute_regression_metrics(y_val, baseline_rm.predict(val_df))
        val_last_metrics = compute_regression_metrics(y_val, baseline_last.predict(val_df))
        val_rf_metrics = compute_regression_metrics(y_val, rf_forecaster.predict(val_df))

        test_rm_metrics = compute_regression_metrics(y_test, baseline_rm.predict(test_df))
        test_last_metrics = compute_regression_metrics(y_test, baseline_last.predict(test_df))
        test_rf_metrics = compute_regression_metrics(y_test, rf_forecaster.predict(test_df))

        models_by_horizon[h] = rf_forecaster
        baselines_by_horizon[h] = baseline_rm
        metrics_by_horizon[h] = {
            "horizon_steps": h,
            "window_size": window_size,
            "split_sizes": {
                "train": len(train_df),
                "val": len(val_df),
                "test": len(test_df),
            },
            "validation": {
                "baseline_rolling_mean": val_rm_metrics,
                "baseline_last_value": val_last_metrics,
                "random_forest": val_rf_metrics,
            },
            "test": {
                "baseline_rolling_mean": test_rm_metrics,
                "baseline_last_value": test_last_metrics,
                "random_forest": test_rf_metrics,
            },
            "top_features": dict(list(rf_forecaster.feature_importances_.items())[:10]),
        }

    primary_model = models_by_horizon[int(primary_horizon)]
    primary_baseline = baselines_by_horizon[int(primary_horizon)]

    bundle = {
        "version": "1.0.0",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "window_size": window_size,
        "primary_horizon": int(primary_horizon),
        "feature_columns": list(FEATURE_COLUMNS),
        "primary_model": primary_model,
        "primary_baseline": primary_baseline,
        "models_by_horizon": models_by_horizon,
        "baselines_by_horizon": baselines_by_horizon,
        "metrics_by_horizon": metrics_by_horizon,
        "disclaimer": SYNTHETIC_DATA_DISCLAIMER,
    }

    if model_output_path is not None:
        model_path = Path(model_output_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, model_path)

    if metadata_output_path is not None:
        meta_path = Path(metadata_output_path)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_payload = {
            "version": bundle["version"],
            "trained_at_utc": bundle["trained_at_utc"],
            "window_size": window_size,
            "primary_horizon": int(primary_horizon),
            "available_horizons": unique_horizons,
            "feature_columns": list(FEATURE_COLUMNS),
            "metrics_by_horizon": {str(k): v for k, v in metrics_by_horizon.items()},
            "disclaimer": SYNTHETIC_DATA_DISCLAIMER,
        }
        meta_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Baseline and Random Forest demand forecasting models."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/workload.csv",
        help="Path to input workload CSV (default: data/workload.csv)",
    )
    parser.add_argument(
        "--window-size",
        type=str,
        default="1min",
        help="Time window aggregation size (default: 1min)",
    )
    parser.add_argument(
        "--primary-horizon",
        type=int,
        default=1,
        help="Primary forecast horizon in steps (default: 1)",
    )
    parser.add_argument(
        "--model-out",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Output Joblib model path (default: models/rf_demand_model.joblib)",
    )
    parser.add_argument(
        "--meta-out",
        type=str,
        default=str(DEFAULT_METADATA_PATH),
        help="Output JSON metadata path (default: models/model_metadata.json)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for RandomForestRegressor (default: 42)",
    )
    args = parser.parse_args()

    # Import from canonical module namespace when executed via `python -m src.train_model`
    # so Joblib/Pickle stores `src.train_model.RandomForestDemandForecaster` instead of `__main__`
    from src.train_model import train_and_evaluate_models as _canonical_train

    bundle = _canonical_train(
        workload_source=args.data,
        window_size=args.window_size,
        primary_horizon=args.primary_horizon,
        random_state=args.seed,
        model_output_path=args.model_out,
        metadata_output_path=args.meta_out,
    )

    h = bundle["primary_horizon"]
    m = bundle["metrics_by_horizon"][h]["test"]
    print(f"Models trained and saved to {args.model_out}")
    print(
        f"[Horizon h={h} Test Metrics] "
        f"Baseline (Rolling Mean): MAE={m['baseline_rolling_mean']['mae']:.2f}, "
        f"RMSE={m['baseline_rolling_mean']['rmse']:.2f} | "
        f"Baseline (Last Value): MAE={m['baseline_last_value']['mae']:.2f}, "
        f"RMSE={m['baseline_last_value']['rmse']:.2f} | "
        f"Random Forest: MAE={m['random_forest']['mae']:.2f}, "
        f"RMSE={m['random_forest']['rmse']:.2f}"
    )
    print(f"Note: {SYNTHETIC_DATA_DISCLAIMER}")


if __name__ == "__main__":
    main()
