"""
Automated tests for the Discrete-Time Scaling Simulator and FastAPI Endpoints
(Features 5, 6, 7 & 9).
"""

from __future__ import annotations

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from api.main import app
from src.generate_workload import generate_synthetic_workload
from src.predict_demand import predict_workload_demand
from src.simulator import SimulationConfig, run_scaling_simulation


def test_simulator_reproducibility_and_bounds() -> None:
    df = generate_synthetic_workload(n_minutes=300, seed=77)
    pred_res = predict_workload_demand(df, horizon_steps=1, include_unseen_tail=False)
    eval_df = pred_res["predictions_df"]

    cfg = SimulationConfig(
        min_concurrency=2,
        max_concurrency=25,
        fixed_concurrency=6,
        safety_factor=1.25,
    )
    sim1 = run_scaling_simulation(eval_df, config=cfg)
    sim2 = run_scaling_simulation(eval_df, config=cfg)

    pd.testing.assert_frame_equal(sim1["timeline_df"], sim2["timeline_df"])

    tl = sim1["timeline_df"]
    for col in (
        "fixed_warm_concurrency",
        "reactive_warm_concurrency",
        "predictive_warm_concurrency",
    ):
        assert (tl[col] >= 2).all()
        assert (tl[col] <= 25).all()


def test_simulator_has_no_lookahead_bias() -> None:
    """
    Verify that altering actual target invocations in window i does NOT change the warm
    concurrency provisioned for window i by either the Predictive or Reactive policies.
    """
    df = generate_synthetic_workload(n_minutes=200, seed=19)
    pred_res = predict_workload_demand(df, horizon_steps=1, include_unseen_tail=False)
    base_eval = pred_res["predictions_df"].copy().reset_index(drop=True)

    mutated_eval = base_eval.copy()
    spike_idx = 50
    mutated_eval.loc[spike_idx, "target_invocations"] = 9500.0

    cfg = SimulationConfig(min_concurrency=1, max_concurrency=100)
    sim_base = run_scaling_simulation(base_eval, config=cfg)
    sim_mut = run_scaling_simulation(mutated_eval, config=cfg)

    # At spike_idx itself, neither predictive nor reactive could have seen target_invocations[spike_idx] yet
    assert (
        sim_base["timeline_df"].loc[spike_idx, "predictive_warm_concurrency"]
        == sim_mut["timeline_df"].loc[spike_idx, "predictive_warm_concurrency"]
    )
    assert (
        sim_base["timeline_df"].loc[spike_idx, "reactive_warm_concurrency"]
        == sim_mut["timeline_df"].loc[spike_idx, "reactive_warm_concurrency"]
    )

    # One step LATER (spike_idx + 1), reactive policy reacts to the spike observed at spike_idx
    assert (
        sim_mut["timeline_df"].loc[spike_idx + 1, "reactive_warm_concurrency"]
        > sim_base["timeline_df"].loc[spike_idx + 1, "reactive_warm_concurrency"]
    )


def test_cold_start_proxy_does_not_equate_all_excess_invocations_to_cold_starts() -> None:
    """
    When 300 invocations arrive in 60s with 200ms duration (L_avg = 1.0, peak ~ 2 sandboxes)
    and warm concurrency is 1, only 1 new cold sandbox is initialized — NOT 299 cold starts.
    """
    df = generate_synthetic_workload(n_minutes=180, seed=42)
    pred_res = predict_workload_demand(df, horizon_steps=1, include_unseen_tail=False)
    eval_df = pred_res["predictions_df"].head(30).copy()

    cfg = SimulationConfig(min_concurrency=1, max_concurrency=40, fixed_concurrency=1)
    sim = run_scaling_simulation(eval_df, config=cfg)
    fixed_summary = sim["summaries"]["fixed"]

    assert fixed_summary["simulated_cold_start_sandboxes"] < fixed_summary["total_invocations"] * 0.2


def test_fastapi_endpoints() -> None:
    client = TestClient(app)

    # 1. GET /health
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "healthy"

    # 2. GET /api/telemetry
    r_tel = client.get("/api/telemetry?limit=25&window_size=1min")
    assert r_tel.status_code == 200
    tel_data = r_tel.json()
    assert tel_data["returned_windows"] == 25
    assert len(tel_data["records"]) == 25

    # 3. POST /api/recommend (valid & invalid bounds)
    r_rec = client.post(
        "/api/recommend",
        json={
            "predicted_invocations": 180.0,
            "avg_duration_ms": 250.0,
            "safety_factor": 1.25,
            "min_concurrency": 1,
            "max_concurrency": 30,
        },
    )
    assert r_rec.status_code == 200
    rec_json = r_rec.json()
    assert 1 <= rec_json["recommended_concurrency"] <= 30

    r_rec_bad = client.post(
        "/api/recommend",
        json={
            "predicted_invocations": 180.0,
            "avg_duration_ms": 250.0,
            "min_concurrency": 25,
            "max_concurrency": 10,
        },
    )
    assert r_rec_bad.status_code == 400

    # 4. POST /api/predict
    r_pred = client.post(
        "/api/predict",
        json={"horizon_steps": 1, "window_size": "1min", "model_type": "random_forest", "recent_limit": 20},
    )
    assert r_pred.status_code == 200
    pred_json = r_pred.json()
    assert len(pred_json["predictions"]) == 20
    assert "next_window_forecast" in pred_json

    # 5. POST /api/simulate
    r_sim = client.post(
        "/api/simulate",
        json={
            "horizon_steps": 1,
            "safety_factor": 1.25,
            "min_concurrency": 1,
            "max_concurrency": 40,
            "timeline_limit": 30,
        },
    )
    assert r_sim.status_code == 200
    sim_json = r_sim.json()
    assert set(sim_json["summaries"].keys()) == {"fixed", "reactive", "predictive"}

    # 6. GET /api/evaluation
    r_eval = client.get("/api/evaluation?horizon_steps=1")
    assert r_eval.status_code == 200
    eval_json = r_eval.json()
    assert "forecast_evaluation" in eval_json
    assert "policy_comparison" in eval_json
    assert "feature_importances" in eval_json

    # 7. POST /api/telemetry/upload (valid & invalid CSV) and /api/telemetry/reset
    valid_csv = (
        "timestamp,invocations,avg_duration_ms\n"
        + "\n".join(
            f"2026-03-01 00:{i:02d}:00,{100 + i * 2},{350.0}" for i in range(40)
        )
    )
    r_up = client.post(
        "/api/telemetry/upload",
        files={"file": ("custom.csv", valid_csv.encode("utf-8"), "text/csv")},
    )
    assert r_up.status_code == 200
    assert r_up.json()["rows_validated"] == 40

    bad_csv = "timestamp,invocations\n2026-03-01 00:00:00,-5\n"
    r_up_bad = client.post(
        "/api/telemetry/upload",
        files={"file": ("bad.csv", bad_csv.encode("utf-8"), "text/csv")},
    )
    assert r_up_bad.status_code == 400

    r_reset = client.post("/api/telemetry/reset")
    assert r_reset.status_code == 200
    assert r_reset.json()["is_custom_telemetry"] is False
