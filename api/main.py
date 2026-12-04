
from __future__ import annotations

import io
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.evaluation import evaluate_end_to_end
from src.generate_workload import (
    REQUIRED_COLUMNS,
    WorkloadValidationError,
    generate_synthetic_workload,
    load_and_validate_workload,
)
from src.predict_demand import (
    load_model_bundle,
    predict_workload_demand,
)
from src.preprocess import aggregate_time_windows, chronological_split
from src.recommend_concurrency import (
    ConcurrencyRecommendationConfig,
    RecommendationInputError,
    recommend_concurrency_series,
    recommend_concurrency_step,
)
from src.simulator import SimulationConfig, run_scaling_simulation
from src.train_model import (
    DEFAULT_METADATA_PATH,
    DEFAULT_MODEL_PATH,
    InsufficientTrainingDataError,
    train_and_evaluate_models,
)


DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "workload.csv"
BUNDLED_MODEL_PATH = PROJECT_ROOT / "models" / "rf_demand_model.joblib"
BUNDLED_METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
TMP_STATE_DIR = Path(tempfile.gettempdir()) / "warm_lambda_ai"


def _is_writable_dir(path: Path) -> bool:
    if os.getenv("VERCEL"):
        return False
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False

app = FastAPI(
    title="Warm Lambda AI — Predictive Serverless Concurrency Optimizer API",
    description=(
        "Academic research prototype for forecasting serverless invocation demand and "
        "computing bounded, hysteresis-aware warm concurrency recommendations using Little's Law."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class _WorkloadState:
    """In-memory tracker for the currently active workload dataset and model paths."""

    def __init__(self) -> None:
        self.custom_df: Optional[pd.DataFrame] = None
        self.source_label: str = "Default Synthetic Trace (data/workload.csv)"
        self.is_custom: bool = False
        self.data_path: Path = DEFAULT_DATA_PATH
        self.model_path: Path = BUNDLED_MODEL_PATH
        self.metadata_path: Path = BUNDLED_METADATA_PATH

    def writable_paths(self) -> tuple[Path, Path, Path]:
        if _is_writable_dir(PROJECT_ROOT / "data") and _is_writable_dir(PROJECT_ROOT / "models"):
            return DEFAULT_DATA_PATH, BUNDLED_MODEL_PATH, BUNDLED_METADATA_PATH
        TMP_STATE_DIR.mkdir(parents=True, exist_ok=True)
        return (
            TMP_STATE_DIR / "workload.csv",
            TMP_STATE_DIR / "rf_demand_model.joblib",
            TMP_STATE_DIR / "model_metadata.json",
        )

    def get_source(self) -> Any:
        if self.is_custom and self.custom_df is not None:
            return self.custom_df
        if not self.data_path.exists():
            data_out, _, _ = self.writable_paths()
            generate_synthetic_workload(output_path=data_out)
            self.data_path = data_out
        return self.data_path

    def set_custom(self, df: pd.DataFrame, filename: str) -> None:
        self.custom_df = df.copy()
        self.source_label = f"Uploaded CSV ({filename}, {len(df)} rows)"
        self.is_custom = True

    def reset_to_default(self) -> None:
        self.custom_df = None
        self.data_path = DEFAULT_DATA_PATH
        self.model_path = BUNDLED_MODEL_PATH
        self.metadata_path = BUNDLED_METADATA_PATH
        self.source_label = "Default Synthetic Trace (data/workload.csv)"
        self.is_custom = False


WORKLOAD_STATE = _WorkloadState()




class TelemetryRecord(BaseModel):
    timestamp: str
    invocations: float = Field(..., ge=0, description="Invocation count in time window")
    avg_duration_ms: float = Field(..., gt=0, description="Average execution duration in ms")
    p95_duration_ms: Optional[float] = Field(None, gt=0)
    errors: Optional[int] = Field(0, ge=0)
    regime: Optional[str] = "custom"


class HealthResponse(BaseModel):
    status: str
    version: str
    telemetry_available: bool
    telemetry_path: str
    active_source_label: str
    is_custom_telemetry: bool
    model_loaded: bool
    model_path: str
    available_horizons: List[int]


class GenerateWorkloadRequest(BaseModel):
    n_minutes: int = Field(2880, ge=60, le=14400, description="Number of 1-minute windows")
    base_duration_ms: float = Field(
        420.0, gt=10.0, le=5000.0, description="Baseline execution duration in ms"
    )
    seed: int = Field(42, ge=1, le=999999, description="Random seed for reproducibility")


class PredictRequest(BaseModel):
    horizon_steps: int = Field(1, ge=1, le=60, description="Forecast horizon in time windows")
    window_size: str = Field("1min", description="Aggregation window size (e.g., '1min', '5min')")
    model_type: Literal[
        "random_forest", "baseline_rolling_mean", "baseline_last_value", "both"
    ] = Field("random_forest", description="Forecasting model to use")
    recent_limit: int = Field(240, ge=1, le=2000, description="Number of recent windows to return")
    eval_test_split_only: bool = Field(
        True, description="If True, returns the held-out chronological test split timeline."
    )
    safety_factor: float = Field(1.25, gt=0.0, le=10.0)
    min_concurrency: int = Field(1, ge=0, le=5000)
    max_concurrency: int = Field(50, ge=1, le=5000)
    enable_burst_adjustment: bool = True
    scale_down_cooldown_windows: int = Field(3, ge=0, le=60)
    hysteresis_deadband: int = Field(1, ge=0, le=100)
    telemetry: Optional[List[TelemetryRecord]] = Field(
        None,
        description="Optional custom telemetry trace; uses active backend dataset when omitted.",
    )


class RecommendRequest(BaseModel):
    predicted_invocations: float = Field(
        ..., ge=0.0, description="Predicted invocation demand in the target window"
    )
    avg_duration_ms: float = Field(
        ..., gt=0.0, description="Expected average execution duration in milliseconds"
    )
    window_seconds: float = Field(
        60.0, gt=0.0, description="Duration of the forecast window in seconds"
    )
    horizon_steps: int = Field(1, ge=1, le=60, description="Forecast horizon in steps")
    safety_factor: float = Field(1.25, gt=0.0, le=10.0, description="Multiplicative safety margin")
    min_concurrency: int = Field(1, ge=0, le=5000, description="Minimum warm concurrency bound")
    max_concurrency: int = Field(50, ge=1, le=5000, description="Maximum warm concurrency bound")
    current_concurrency: Optional[int] = Field(
        None, ge=0, le=5000, description="Currently provisioned warm concurrency"
    )
    low_demand_streak: int = Field(
        0, ge=0, le=1000, description="Consecutive preceding windows with lower desired concurrency"
    )
    rolling_std_invocations: float = Field(
        0.0, ge=0.0, description="Recent rolling standard deviation of window invocations"
    )
    growth_rate: float = Field(0.0, description="Recent relative traffic growth rate")
    enable_burst_adjustment: bool = Field(
        True, description="Include variance and Poisson clumpiness burst buffer"
    )
    burst_std_multiplier: float = Field(1.0, ge=0.0, le=10.0)
    scale_down_cooldown_windows: int = Field(3, ge=0, le=60)
    hysteresis_deadband: int = Field(1, ge=0, le=100)
    max_scale_down_fraction: float = Field(0.35, gt=0.0, le=1.0)


class SimulateRequest(BaseModel):
    horizon_steps: int = Field(1, ge=1, le=30)
    window_size: str = Field("1min")
    model_type: Literal[
        "random_forest", "baseline_rolling_mean", "baseline_last_value"
    ] = Field("random_forest")
    safety_factor: float = Field(1.25, gt=0.0, le=10.0)
    min_concurrency: int = Field(1, ge=0, le=5000)
    max_concurrency: int = Field(50, ge=1, le=5000)
    fixed_concurrency: Optional[int] = Field(None, ge=0, le=5000)
    enable_burst_adjustment: bool = True
    scale_down_cooldown_windows: int = Field(3, ge=0, le=60)
    hysteresis_deadband: int = Field(1, ge=0, le=100)
    reactive_delay_windows: int = Field(1, ge=1, le=10)
    eval_test_split_only: bool = Field(
        True, description="If True, evaluates strictly on the held-out chronological test split."
    )
    timeline_limit: int = Field(300, ge=10, le=2000)




def _ensure_model_trained() -> None:
    if not WORKLOAD_STATE.data_path.exists():
        data_out, _, _ = WORKLOAD_STATE.writable_paths()
        generate_synthetic_workload(output_path=data_out)
        WORKLOAD_STATE.data_path = data_out

    needs_train = not WORKLOAD_STATE.model_path.exists()
    if not needs_train:
        try:
            load_model_bundle(WORKLOAD_STATE.model_path)
        except Exception:
            needs_train = True

    if needs_train:
        _, model_out, meta_out = WORKLOAD_STATE.writable_paths()
        train_and_evaluate_models(
            workload_source=WORKLOAD_STATE.data_path,
            model_output_path=model_out,
            metadata_output_path=meta_out,
        )
        WORKLOAD_STATE.model_path = model_out
        WORKLOAD_STATE.metadata_path = meta_out




@app.get("/health", response_model=HealthResponse, tags=["System"])
def get_health() -> HealthResponse:
    """Return service health and model/telemetry readiness status."""
    telemetry_ok = WORKLOAD_STATE.data_path.exists() or WORKLOAD_STATE.is_custom
    model_ok = False
    horizons: List[int] = []
    if WORKLOAD_STATE.model_path.exists():
        try:
            bundle = load_model_bundle(WORKLOAD_STATE.model_path)
            model_ok = True
            horizons = sorted(int(k) for k in bundle.get("models_by_horizon", {}).keys())
        except Exception:
            model_ok = False

    return HealthResponse(
        status="healthy",
        version="1.0.0",
        telemetry_available=telemetry_ok,
        telemetry_path="data/workload.csv",
        active_source_label=WORKLOAD_STATE.source_label,
        is_custom_telemetry=WORKLOAD_STATE.is_custom,
        model_loaded=model_ok,
        model_path="models/rf_demand_model.joblib",
        available_horizons=horizons,
    )


@app.get("/api/telemetry", tags=["Telemetry"])
def get_telemetry(
    limit: int = Query(200, ge=1, le=5000, description="Max recent windows to return"),
    window_size: str = Query("1min", description="Time window aggregation (e.g. '1min', '5min')"),
) -> Dict[str, Any]:
   
    try:
        source = WORKLOAD_STATE.get_source()
        raw_df = load_and_validate_workload(source)
        agg_df = aggregate_time_windows(raw_df, window_size=window_size)
    except (WorkloadValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tail_df = agg_df.tail(limit).copy()
    tail_df["timestamp"] = tail_df["timestamp"].astype(str)

    return {
        "active_source_label": WORKLOAD_STATE.source_label,
        "is_custom_telemetry": WORKLOAD_STATE.is_custom,
        "required_columns": list(REQUIRED_COLUMNS),
        "total_windows": int(len(agg_df)),
        "returned_windows": int(len(tail_df)),
        "window_size": window_size,
        "summary": {
            "min_invocations": float(agg_df["invocations"].min()),
            "mean_invocations": round(float(agg_df["invocations"].mean()), 2),
            "max_invocations": float(agg_df["invocations"].max()),
            "mean_duration_ms": round(float(agg_df["avg_duration_ms"].mean()), 2),
            "regimes": agg_df["regime"].value_counts().to_dict(),
        },
        "records": tail_df.to_dict(orient="records"),
    }


@app.post("/api/telemetry/upload", tags=["Telemetry"])
async def post_upload_telemetry(file: UploadFile = File(...)) -> Dict[str, Any]:
 
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a .csv file containing timestamp, invocations, and avg_duration_ms.",
        )
    try:
        content = await file.read()
        raw_csv_df = pd.read_csv(io.BytesIO(content))
        validated_df = load_and_validate_workload(raw_csv_df)
    except WorkloadValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Failed to parse uploaded CSV file: {exc}"
        ) from exc

    WORKLOAD_STATE.set_custom(validated_df, file.filename)
    return {
        "status": "uploaded",
        "active_source_label": WORKLOAD_STATE.source_label,
        "rows_validated": int(len(validated_df)),
        "summary": {
            "min_invocations": float(validated_df["invocations"].min()),
            "mean_invocations": round(float(validated_df["invocations"].mean()), 2),
            "max_invocations": float(validated_df["invocations"].max()),
            "mean_duration_ms": round(float(validated_df["avg_duration_ms"].mean()), 2),
            "regimes": validated_df["regime"].value_counts().to_dict(),
        },
    }


@app.post("/api/telemetry/generate", tags=["Telemetry"])
def post_generate_telemetry(req: GenerateWorkloadRequest) -> Dict[str, Any]:

    try:
        data_out, model_out, meta_out = WORKLOAD_STATE.writable_paths()
        df = generate_synthetic_workload(
            n_minutes=req.n_minutes,
            base_duration_ms=req.base_duration_ms,
            seed=req.seed,
            output_path=data_out,
        )
        bundle = train_and_evaluate_models(
            workload_source=data_out,
            model_output_path=model_out,
            metadata_output_path=meta_out,
            random_state=req.seed,
        )
        WORKLOAD_STATE.reset_to_default()
        WORKLOAD_STATE.data_path = data_out
        WORKLOAD_STATE.model_path = model_out
        WORKLOAD_STATE.metadata_path = meta_out
        WORKLOAD_STATE.source_label = (
            f"Default Synthetic Trace (data/workload.csv, {len(df)} windows, seed={req.seed})"
        )
    except (WorkloadValidationError, InsufficientTrainingDataError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    h = bundle["primary_horizon"]
    return {
        "status": "generated_and_trained",
        "active_source_label": WORKLOAD_STATE.source_label,
        "rows_generated": int(len(df)),
        "primary_horizon_test_metrics": bundle["metrics_by_horizon"][h]["test"],
        "summary": {
            "min_invocations": float(df["invocations"].min()),
            "mean_invocations": round(float(df["invocations"].mean()), 2),
            "max_invocations": float(df["invocations"].max()),
            "mean_duration_ms": round(float(df["avg_duration_ms"].mean()), 2),
            "regimes": df["regime"].value_counts().to_dict(),
        },
    }


@app.post("/api/telemetry/reset", tags=["Telemetry"])
def post_reset_telemetry() -> Dict[str, Any]:
    """Reset the active telemetry dataset back to the default `data/workload.csv`."""
    WORKLOAD_STATE.reset_to_default()
    _ensure_model_trained()
    return {
        "status": "reset",
        "active_source_label": WORKLOAD_STATE.source_label,
        "is_custom_telemetry": WORKLOAD_STATE.is_custom,
    }


@app.post("/api/predict", tags=["Forecasting"])
def post_predict(req: PredictRequest) -> Dict[str, Any]:

    try:
        if req.min_concurrency > req.max_concurrency:
            raise RecommendationInputError(
                f"min_concurrency ({req.min_concurrency}) cannot exceed "
                f"max_concurrency ({req.max_concurrency})."
            )

        if req.telemetry is not None:
            if len(req.telemetry) == 0:
                raise WorkloadValidationError("Provided telemetry list cannot be empty.")
            workload_source: Any = pd.DataFrame([r.model_dump() for r in req.telemetry])
        else:
            _ensure_model_trained()
            workload_source = WORKLOAD_STATE.get_source()

        result = predict_workload_demand(
            workload_source=workload_source,
            horizon_steps=req.horizon_steps,
            window_size=req.window_size,
            model_type=req.model_type,
            model_path=WORKLOAD_STATE.model_path,
            include_unseen_tail=True,
        )

        full_df = result["predictions_df"]
        supervised_df = full_df.dropna(subset=["target_invocations"]).reset_index(drop=True)

        if req.eval_test_split_only and len(supervised_df) >= 30:
            _, _, series_input_df = chronological_split(supervised_df, 0.70, 0.15, 0.15)
        elif len(supervised_df) > 0:
            series_input_df = supervised_df
        else:
            series_input_df = full_df

        window_seconds = float(pd.to_timedelta(req.window_size).total_seconds())
        rec_cfg = ConcurrencyRecommendationConfig(
            window_seconds=window_seconds,
            horizon_steps=req.horizon_steps,
            safety_factor=req.safety_factor,
            min_concurrency=req.min_concurrency,
            max_concurrency=req.max_concurrency,
            enable_burst_adjustment=req.enable_burst_adjustment,
            scale_down_cooldown_windows=req.scale_down_cooldown_windows,
            hysteresis_deadband=req.hysteresis_deadband,
        )

        rec_series_df = recommend_concurrency_series(
            df=series_input_df,
            prediction_col="predicted_invocations",
            duration_col="avg_duration_ms",
            config=rec_cfg,
        )

        next_info = result["next_window_forecast"]
        prev_conc = (
            int(rec_series_df["recommended_concurrency"].iloc[-1])
            if len(rec_series_df) > 0
            else None
        )
        prev_streak = (
            int(rec_series_df["low_demand_streak"].iloc[-1]) if len(rec_series_df) > 0 else 0
        )
        next_rec = recommend_concurrency_step(
            predicted_invocations=next_info["predicted_invocations"],
            avg_duration_ms=next_info["current_avg_duration_ms"],
            config=rec_cfg,
            current_concurrency=prev_conc,
            low_demand_streak=prev_streak,
            rolling_std_invocations=next_info["rolling_std_5"],
            growth_rate=next_info["growth_rate_1"],
        )
    except (
        WorkloadValidationError,
        RecommendationInputError,
        InsufficientTrainingDataError,
        ValueError,
    ) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pred_df = rec_series_df.tail(req.recent_limit).copy()
    pred_df["timestamp"] = pred_df["timestamp"].astype(str)
    pred_df["target_timestamp"] = pred_df["target_timestamp"].astype(str)
    pred_df["target_invocations"] = pred_df["target_invocations"].where(
        pred_df["target_invocations"].notna(), None
    )

    return {
        "active_source_label": WORKLOAD_STATE.source_label,
        "is_custom_telemetry": WORKLOAD_STATE.is_custom,
        "model_used": result["model_used"],
        "fallback_used": result["fallback_used"],
        "fallback_reason": result["fallback_reason"],
        "horizon_steps": req.horizon_steps,
        "window_size": req.window_size,
        "total_eval_windows": int(len(rec_series_df)),
        "next_window_forecast": next_info,
        "next_window_recommendation": next_rec.to_dict(),
        "metrics": result["metrics"],
        "disclaimer": result["disclaimer"],
        "predictions": pred_df.to_dict(orient="records"),
    }


@app.post("/api/recommend", tags=["Recommendation"])
def post_recommend(req: RecommendRequest) -> Dict[str, Any]:

    try:
        cfg = ConcurrencyRecommendationConfig(
            window_seconds=req.window_seconds,
            horizon_steps=req.horizon_steps,
            safety_factor=req.safety_factor,
            min_concurrency=req.min_concurrency,
            max_concurrency=req.max_concurrency,
            enable_burst_adjustment=req.enable_burst_adjustment,
            burst_std_multiplier=req.burst_std_multiplier,
            scale_down_cooldown_windows=req.scale_down_cooldown_windows,
            hysteresis_deadband=req.hysteresis_deadband,
            max_scale_down_fraction=req.max_scale_down_fraction,
        )
        res = recommend_concurrency_step(
            predicted_invocations=req.predicted_invocations,
            avg_duration_ms=req.avg_duration_ms,
            config=cfg,
            current_concurrency=req.current_concurrency,
            low_demand_streak=req.low_demand_streak,
            rolling_std_invocations=req.rolling_std_invocations,
            growth_rate=req.growth_rate,
        )
    except RecommendationInputError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return res.to_dict()


@app.post("/api/simulate", tags=["Simulation"])
def post_simulate(req: SimulateRequest) -> Dict[str, Any]:

    try:
        if req.min_concurrency > req.max_concurrency:
            raise RecommendationInputError(
                f"min_concurrency ({req.min_concurrency}) cannot exceed "
                f"max_concurrency ({req.max_concurrency})."
            )
        _ensure_model_trained()
        workload_source = WORKLOAD_STATE.get_source()

        pred_res = predict_workload_demand(
            workload_source=workload_source,
            horizon_steps=req.horizon_steps,
            window_size=req.window_size,
            model_type=req.model_type,
            model_path=WORKLOAD_STATE.model_path,
            include_unseen_tail=False,
        )
        full_df = pred_res["predictions_df"]
        if req.eval_test_split_only and len(full_df) >= 30:
            _, _, eval_df = chronological_split(full_df, 0.70, 0.15, 0.15)
        else:
            eval_df = full_df

        window_seconds = float(pd.to_timedelta(req.window_size).total_seconds())
        sim_cfg = SimulationConfig(
            window_seconds=window_seconds,
            horizon_steps=req.horizon_steps,
            safety_factor=req.safety_factor,
            min_concurrency=req.min_concurrency,
            max_concurrency=req.max_concurrency,
            fixed_concurrency=req.fixed_concurrency,
            enable_burst_adjustment=req.enable_burst_adjustment,
            scale_down_cooldown_windows=req.scale_down_cooldown_windows,
            hysteresis_deadband=req.hysteresis_deadband,
            reactive_delay_windows=req.reactive_delay_windows,
        )
        sim_out = run_scaling_simulation(
            eval_df=eval_df,
            config=sim_cfg,
            prediction_col="predicted_invocations",
        )
    except (
        WorkloadValidationError,
        RecommendationInputError,
        InsufficientTrainingDataError,
        ValueError,
    ) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tl_df = sim_out["timeline_df"].tail(req.timeline_limit).copy()
    tl_df["fixed_cum_cold_sandboxes"] = np.cumsum(tl_df["fixed_cold_sandboxes"]).astype(int)
    tl_df["reactive_cum_cold_sandboxes"] = np.cumsum(tl_df["reactive_cold_sandboxes"]).astype(int)
    tl_df["predictive_cum_cold_sandboxes"] = np.cumsum(
        tl_df["predictive_cold_sandboxes"]
    ).astype(int)

    return {
        "config": sim_out["config"],
        "summaries": sim_out["summaries"],
        "comparison_table": sim_out["comparison_table"],
        "assumptions_note": sim_out["assumptions_note"],
        "timeline": tl_df.to_dict(orient="records"),
    }


@app.get("/api/evaluation", tags=["Evaluation"])
def get_evaluation(
    horizon_steps: int = Query(1, ge=1, le=30),
    window_size: str = Query("1min"),
    safety_factor: float = Query(1.25, gt=0.0, le=10.0),
    min_concurrency: int = Query(1, ge=0, le=5000),
    max_concurrency: int = Query(50, ge=1, le=5000),
    fixed_concurrency: Optional[int] = Query(None, ge=0, le=5000),
    enable_burst_adjustment: bool = Query(True),
    scale_down_cooldown_windows: int = Query(3, ge=0, le=60),
) -> Dict[str, Any]:

    try:
        if min_concurrency > max_concurrency:
            raise RecommendationInputError(
                f"min_concurrency ({min_concurrency}) cannot exceed max_concurrency ({max_concurrency})."
            )
        _ensure_model_trained()
        workload_source = WORKLOAD_STATE.get_source()

        report = evaluate_end_to_end(
            workload_source=workload_source,
            horizon_steps=horizon_steps,
            window_size=window_size,
            safety_factor=safety_factor,
            min_concurrency=min_concurrency,
            max_concurrency=max_concurrency,
            fixed_concurrency=fixed_concurrency,
            enable_burst_adjustment=enable_burst_adjustment,
            scale_down_cooldown_windows=scale_down_cooldown_windows,
            model_path=WORKLOAD_STATE.model_path,
            save_report_path=None,
        )

        feature_importances: Dict[str, float] = {}
        if WORKLOAD_STATE.model_path.exists():
            bundle = load_model_bundle(WORKLOAD_STATE.model_path)
            h_models = bundle.get("models_by_horizon", {})
            target_m = h_models.get(int(horizon_steps)) or bundle.get("primary_model")
            if target_m is not None and hasattr(target_m, "feature_importances_"):
                feature_importances = dict(list(target_m.feature_importances_.items())[:10])
    except (
        WorkloadValidationError,
        RecommendationInputError,
        InsufficientTrainingDataError,
        ValueError,
    ) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    payload = {k: v for k, v in report.items() if k != "timeline_df"}
    payload["feature_importances"] = feature_importances
    return payload
