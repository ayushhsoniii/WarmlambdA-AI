"""
End-to-End Evaluation Pipeline (Feature 6).

Runs reproducible forecasting and scaling-policy experiments across held-out chronological
test windows. Compares:
1. Forecast accuracy: Baseline (Rolling Mean), Baseline (Last Observation), and Random Forest
   using MAE and RMSE across overall test windows and individual traffic regimes.
2. Scaling strategies: Fixed Capacity, Reactive Scaling, and Predictive Scaling (both Baseline-driven
   and Random-Forest-driven) using simulated cold-start exposure, warm capacity usage,
   idle reserved capacity, utilization, and concurrency shortfall.
3. Trade-off analysis: Explicitly documents when predictive scaling outperforms reactive/fixed
   policies and where forecast errors or sudden unpredicted spikes create trade-offs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from src.predict_demand import predict_workload_demand
from src.preprocess import chronological_split
from src.simulator import SIMULATOR_ASSUMPTIONS_NOTE, SimulationConfig, run_scaling_simulation
from src.train_model import (
    DEFAULT_MODEL_PATH,
    SYNTHETIC_DATA_DISCLAIMER,
    compute_regression_metrics,
)


DEFAULT_EVAL_REPORT_PATH = Path("models/evaluation_report.json")


def evaluate_end_to_end(
    workload_source: Union[str, Path, pd.DataFrame] = "data/workload.csv",
    horizon_steps: int = 1,
    window_size: str = "1min",
    safety_factor: float = 1.25,
    min_concurrency: int = 1,
    max_concurrency: int = 50,
    fixed_concurrency: Optional[int] = None,
    enable_burst_adjustment: bool = True,
    scale_down_cooldown_windows: int = 3,
    model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
    save_report_path: Optional[Union[str, Path]] = DEFAULT_EVAL_REPORT_PATH,
) -> Dict[str, Any]:
    """
    Execute the complete evaluation benchmark on the held-out chronological test split.
    """
    pred_result = predict_workload_demand(
        workload_source=workload_source,
        horizon_steps=horizon_steps,
        window_size=window_size,
        model_type="both",
        model_path=model_path,
        include_unseen_tail=False,
    )
    supervised_df = pred_result["predictions_df"]
    train_df, val_df, test_df = chronological_split(supervised_df, 0.70, 0.15, 0.15)

    y_test = test_df["target_invocations"].to_numpy(dtype=float)
    forecast_metrics = {
        "baseline_rolling_mean": compute_regression_metrics(
            y_test, test_df["predicted_baseline_rolling_mean"]
        ),
        "baseline_last_value": compute_regression_metrics(
            y_test, test_df["predicted_baseline_last_value"]
        ),
        "random_forest": compute_regression_metrics(
            y_test, test_df["predicted_random_forest"]
        ),
    }

    # Per-regime forecast MAE/RMSE on test split
    regime_forecast_metrics: Dict[str, Any] = {}
    if "regime" in test_df.columns:
        for reg_name, group in test_df.groupby("regime"):
            if len(group) > 0:
                yt_g = group["target_invocations"].to_numpy(dtype=float)
                regime_forecast_metrics[str(reg_name)] = {
                    "windows": int(len(group)),
                    "baseline_rolling_mean": compute_regression_metrics(
                        yt_g, group["predicted_baseline_rolling_mean"]
                    ),
                    "random_forest": compute_regression_metrics(
                        yt_g, group["predicted_random_forest"]
                    ),
                }

    sim_config = SimulationConfig(
        window_seconds=float(pd.to_timedelta(window_size).total_seconds()),
        horizon_steps=horizon_steps,
        safety_factor=safety_factor,
        min_concurrency=min_concurrency,
        max_concurrency=max_concurrency,
        fixed_concurrency=fixed_concurrency,
        enable_burst_adjustment=enable_burst_adjustment,
        scale_down_cooldown_windows=scale_down_cooldown_windows,
    )

    sim_result = run_scaling_simulation(
        eval_df=test_df,
        config=sim_config,
        prediction_col="predicted_random_forest",
    )

    # Also evaluate baseline-driven predictive scaling for reference
    baseline_sim_result = run_scaling_simulation(
        eval_df=test_df,
        config=sim_config,
        prediction_col="predicted_baseline_rolling_mean",
    )
    baseline_pred_summary = dict(baseline_sim_result["summaries"]["predictive"])
    baseline_pred_summary["policy"] = "predictive_baseline"

    comparison_table: List[Dict[str, Any]] = [
        sim_result["summaries"]["fixed"],
        sim_result["summaries"]["reactive"],
        baseline_pred_summary,
        sim_result["summaries"]["predictive"],
    ]

    fixed_s = sim_result["summaries"]["fixed"]
    react_s = sim_result["summaries"]["reactive"]
    pred_s = sim_result["summaries"]["predictive"]

    tradeoff_notes = [
        (
            f"Cold-Start Exposure vs. Reactive: Predictive (RF) achieved "
            f"{pred_s['cold_start_exposure_rate_pct']:.2f}% cold-start exposure "
            f"({pred_s['simulated_cold_start_sandboxes']} cold sandboxes) compared to "
            f"{react_s['cold_start_exposure_rate_pct']:.2f}% ({react_s['simulated_cold_start_sandboxes']} "
            "cold sandboxes) for Reactive scaling."
        ),
        (
            f"Warm Capacity vs. Fixed: Fixed provisioning ({sim_result['config']['resolved_fixed_concurrency']} "
            f"units) consumed {fixed_s['total_idle_capacity_minutes']:.1f} idle capacity-minutes, "
            f"whereas Predictive consumed {pred_s['total_idle_capacity_minutes']:.1f} idle capacity-minutes "
            f"with {pred_s['capacity_utilization_pct']:.1f}% utilization."
        ),
        (
            "Inherent Trade-off: Pre-warming capacity ahead of bursts plus conservative "
            "hysteresis cooldown reduces cold-start exposure but intentionally holds extra "
            "warm sandboxes during ramp-downs, increasing average warm concurrency compared "
            "to purely reactive scaling."
        ),
        (
            "Limitation under Unpredictable Spikes: If an instantaneous step-change burst "
            "arrives with zero prior precursor signal and exceeds the forecast horizon, "
            "predictive models cannot anticipate the first window and will fall back to "
            "reactive-like response on that initial spike."
        ),
    ]

    report = {
        "experiment_config": {
            "window_size": window_size,
            "horizon_steps": int(horizon_steps),
            "safety_factor": float(safety_factor),
            "min_concurrency": int(min_concurrency),
            "max_concurrency": int(max_concurrency),
            "resolved_fixed_concurrency": sim_result["config"]["resolved_fixed_concurrency"],
            "enable_burst_adjustment": bool(enable_burst_adjustment),
            "scale_down_cooldown_windows": int(scale_down_cooldown_windows),
            "split_rows": {
                "train": int(len(train_df)),
                "val": int(len(val_df)),
                "test": int(len(test_df)),
            },
        },
        "forecast_evaluation": {
            "overall_test_metrics": forecast_metrics,
            "by_regime_test_metrics": regime_forecast_metrics,
        },
        "policy_comparison": comparison_table,
        "tradeoff_analysis": tradeoff_notes,
        "disclaimers": {
            "synthetic_data": SYNTHETIC_DATA_DISCLAIMER,
            "simulator_proxy": SIMULATOR_ASSUMPTIONS_NOTE,
        },
        "timeline_df": sim_result["timeline_df"],
    }

    if save_report_path is not None:
        out_path = Path(save_report_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {k: v for k, v in report.items() if k != "timeline_df"}
        out_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run end-to-end forecast and scaling policy evaluation."
    )
    parser.add_argument("--data", type=str, default="data/workload.csv")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--safety-factor", type=float, default=1.25)
    parser.add_argument("--min-concurrency", type=int, default=1)
    parser.add_argument("--max-concurrency", type=int, default=50)
    args = parser.parse_args()

    report = evaluate_end_to_end(
        workload_source=args.data,
        horizon_steps=args.horizon,
        safety_factor=args.safety_factor,
        min_concurrency=args.min_concurrency,
        max_concurrency=args.max_concurrency,
    )

    fm = report["forecast_evaluation"]["overall_test_metrics"]
    print("=== FORECAST EVALUATION (Chronological Held-Out Test Split) ===")
    for model_name, metrics in fm.items():
        print(f"  {model_name:24s} -> MAE: {metrics['mae']:6.2f} | RMSE: {metrics['rmse']:6.2f}")

    print("\n=== SCALING STRATEGY COMPARISON ===")
    comp_df = pd.DataFrame(report["policy_comparison"])[
        [
            "policy",
            "simulated_cold_start_sandboxes",
            "simulated_cold_exposed_invocations",
            "cold_start_exposure_rate_pct",
            "avg_warm_concurrency",
            "avg_idle_warm_concurrency",
            "capacity_utilization_pct",
            "total_concurrency_shortfall",
        ]
    ]
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
