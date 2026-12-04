"""
Discrete-Time Serverless Scaling Simulator (Feature 5).

Replays a workload trace chronologically to compare three concurrency provisioning policies
under identical capacity bounds and physical assumptions:

A. Fixed-Capacity Strategy ('fixed'):
   Maintains a static warm concurrency pool throughout the replay.

B. Reactive Strategy ('reactive'):
   Sizes warm concurrency based strictly on *past observed* demand (window t - delay).
   Because reactive scaling responds only after traffic arrives and incurs provisioning
   delay, sudden bursts encounter unwarmed capacity during onset.

C. Predictive Strategy ('predictive'):
   Uses causal demand forecasts issued h steps before window t (using only telemetry
   available at t - h) together with the Little's Law + hysteresis recommendation engine
   to pre-warm capacity before the demand window begins.

COLD-START PROXY DEFINITION & LIMITATIONS:
------------------------------------------
1. This simulator is a discrete-time analytical replay, NOT a measurement of real AWS
   Lambda microVMs (Firecracker).
2. We explicitly DO NOT assume that every invocation above warm capacity causes a cold start.
   Once a cold sandbox is initialized during a 1-minute window, it remains warm and reuses
   its execution environment for subsequent sequential invocations in that window.
3. For each window t:
   - Average active concurrency is L_avg(t) = (N(t) / W) * d(t).
   - Required peak concurrent sandboxes is modeled as:
       C_req(t) = ceil(L_avg(t) + clumpiness_factor * sqrt(L_avg(t)))  for N(t) > 0, else 0.
   - Concurrency shortfall against pre-warmed pool C_warm(t) is:
       shortfall(t) = max(0, C_req(t) - C_warm(t)).
   - Newly initialized cold sandboxes (bounded by max_concurrency) is:
       cold_sandboxes(t) = max(0, min(C_req(t), C_max) - C_warm(t)).
   - Simulated cold-start exposed invocations is:
       cold_exposed_invocations(t) = min(N(t), round(cold_sandboxes(t) * max(1.0, init_latency_ms / d_ms(t)))).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.recommend_concurrency import (
    ConcurrencyRecommendationConfig,
    RecommendationInputError,
    recommend_concurrency_step,
)


SIMULATOR_ASSUMPTIONS_NOTE = (
    "Simulated Cold-Start Proxy Notice: Cold-start figures are discrete-time simulation "
    "proxies derived from estimated peak concurrent sandbox shortfalls and container reuse "
    "within each time window. They are not real cloud provider hardware measurements."
)


@dataclass
class SimulationConfig:
    """Configuration for the 3-policy discrete-time scaling simulator."""

    window_seconds: float = 60.0
    horizon_steps: int = 1
    safety_factor: float = 1.25
    min_concurrency: int = 1
    max_concurrency: int = 50
    fixed_concurrency: Optional[int] = None
    enable_burst_adjustment: bool = True
    burst_std_multiplier: float = 1.0
    scale_down_cooldown_windows: int = 3
    hysteresis_deadband: int = 1
    max_scale_down_fraction: float = 0.35
    reactive_delay_windows: int = 1
    clumpiness_factor: float = 0.75
    cold_start_init_ms: float = 350.0

    def validate(self) -> None:
        rec_cfg = self.to_recommendation_config()
        rec_cfg.validate()
        if int(self.reactive_delay_windows) < 1:
            raise RecommendationInputError("reactive_delay_windows must be >= 1.")
        if not np.isfinite(self.clumpiness_factor) or self.clumpiness_factor < 0:
            raise RecommendationInputError("clumpiness_factor must be finite and >= 0.")
        if not np.isfinite(self.cold_start_init_ms) or self.cold_start_init_ms <= 0:
            raise RecommendationInputError("cold_start_init_ms must be finite and > 0.")
        if self.fixed_concurrency is not None:
            if int(self.fixed_concurrency) < 0:
                raise RecommendationInputError("fixed_concurrency must be >= 0.")

    def to_recommendation_config(self) -> ConcurrencyRecommendationConfig:
        return ConcurrencyRecommendationConfig(
            window_seconds=self.window_seconds,
            horizon_steps=self.horizon_steps,
            safety_factor=self.safety_factor,
            min_concurrency=self.min_concurrency,
            max_concurrency=self.max_concurrency,
            enable_burst_adjustment=self.enable_burst_adjustment,
            burst_std_multiplier=self.burst_std_multiplier,
            scale_down_cooldown_windows=self.scale_down_cooldown_windows,
            hysteresis_deadband=self.hysteresis_deadband,
            max_scale_down_fraction=self.max_scale_down_fraction,
        )


def compute_required_concurrency_proxy(
    invocations: float,
    avg_duration_ms: float,
    window_seconds: float = 60.0,
    clumpiness_factor: float = 0.75,
) -> Tuple[float, int]:
    """
    Compute actual time-averaged concurrency L_avg and required peak concurrent sandboxes C_req
    for a single window.
    """
    if invocations <= 0:
        return 0.0, 0
    l_avg = (float(invocations) / float(window_seconds)) * (float(avg_duration_ms) / 1000.0)
    c_peak = l_avg + float(clumpiness_factor) * math.sqrt(max(l_avg, 0.0))
    return l_avg, int(math.ceil(c_peak))


def _evaluate_policy_trace(
    policy_name: str,
    timestamps: pd.Series,
    regimes: pd.Series,
    actual_invocations: np.ndarray,
    actual_duration_ms: np.ndarray,
    warm_concurrency: np.ndarray,
    cfg: SimulationConfig,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Evaluate cold-start proxy, utilization, idle capacity, and shortfall for a given
    series of provisioned `warm_concurrency` values.
    """
    n = len(actual_invocations)
    l_avg_arr = np.zeros(n, dtype=float)
    c_req_arr = np.zeros(n, dtype=int)
    shortfall_arr = np.zeros(n, dtype=int)
    cold_sandboxes_arr = np.zeros(n, dtype=int)
    cold_invocations_arr = np.zeros(n, dtype=float)
    active_conc_arr = np.zeros(n, dtype=float)
    idle_conc_arr = np.zeros(n, dtype=float)
    throttled_conc_arr = np.zeros(n, dtype=int)

    for i in range(n):
        inv = float(actual_invocations[i])
        dur = float(actual_duration_ms[i])
        warm = int(warm_concurrency[i])

        l_avg, c_req = compute_required_concurrency_proxy(
            invocations=inv,
            avg_duration_ms=dur,
            window_seconds=cfg.window_seconds,
            clumpiness_factor=cfg.clumpiness_factor,
        )
        l_avg_arr[i] = l_avg
        c_req_arr[i] = c_req

        # Concurrency shortfall relative to pre-warmed capacity
        shortfall = max(0, c_req - warm)
        shortfall_arr[i] = shortfall

        # New sandboxes that can actually be spun up within max_concurrency cap
        effective_target = min(c_req, int(cfg.max_concurrency))
        cold_sandboxes = max(0, effective_target - warm)
        cold_sandboxes_arr[i] = cold_sandboxes

        # Unserved concurrency above max_concurrency bound
        throttled_conc_arr[i] = max(0, c_req - int(cfg.max_concurrency))

        # Invocations exposed to cold-start initialization penalty
        if cold_sandboxes > 0 and inv > 0:
            overlap_factor = max(1.0, float(cfg.cold_start_init_ms) / max(dur, 1.0))
            exposed = min(inv, round(cold_sandboxes * overlap_factor))
        else:
            exposed = 0.0
        cold_invocations_arr[i] = exposed

        # Utilized vs idle reserved warm capacity
        active_conc = min(float(warm), float(c_req))
        idle_conc = max(0.0, float(warm) - float(c_req))
        active_conc_arr[i] = active_conc
        idle_conc_arr[i] = idle_conc

    window_minutes = float(cfg.window_seconds) / 60.0
    total_invocations = float(np.sum(actual_invocations))
    total_cold_sandboxes = int(np.sum(cold_sandboxes_arr))
    total_cold_invocations = float(np.sum(cold_invocations_arr))

    cold_exposure_rate_pct = (
        (100.0 * total_cold_invocations / total_invocations) if total_invocations > 0 else 0.0
    )
    active_windows_mask = actual_invocations > 0
    n_active_windows = int(np.sum(active_windows_mask))
    windows_with_cold_start = int(np.sum(cold_sandboxes_arr > 0))
    cold_window_rate_pct = (
        (100.0 * windows_with_cold_start / n_active_windows) if n_active_windows > 0 else 0.0
    )

    total_warm_conc_mins = float(np.sum(warm_concurrency) * window_minutes)
    total_idle_conc_mins = float(np.sum(idle_conc_arr) * window_minutes)
    total_active_conc_mins = float(np.sum(active_conc_arr) * window_minutes)
    utilization_pct = (
        (100.0 * total_active_conc_mins / total_warm_conc_mins)
        if total_warm_conc_mins > 0
        else 0.0
    )

    trace_df = pd.DataFrame(
        {
            "timestamp": timestamps.to_numpy(),
            "regime": regimes.to_numpy(),
            "actual_invocations": actual_invocations,
            "actual_duration_ms": actual_duration_ms,
            "actual_littles_concurrency": np.round(l_avg_arr, 4),
            "required_peak_concurrency": c_req_arr,
            "warm_concurrency": warm_concurrency,
            "active_concurrency": np.round(active_conc_arr, 3),
            "idle_warm_concurrency": np.round(idle_conc_arr, 3),
            "concurrency_shortfall": shortfall_arr,
            "cold_start_sandboxes": cold_sandboxes_arr,
            "cold_exposed_invocations": cold_invocations_arr,
            "throttled_concurrency": throttled_conc_arr,
        }
    )

    summary = {
        "policy": policy_name,
        "windows_evaluated": int(n),
        "total_invocations": int(round(total_invocations)),
        "simulated_cold_start_sandboxes": total_cold_sandboxes,
        "simulated_cold_exposed_invocations": int(round(total_cold_invocations)),
        "cold_start_exposure_rate_pct": round(cold_exposure_rate_pct, 3),
        "cold_start_exposure_denominator": "total_invocations",
        "windows_with_cold_start": windows_with_cold_start,
        "cold_start_window_rate_pct": round(cold_window_rate_pct, 2),
        "avg_warm_concurrency": round(float(np.mean(warm_concurrency)), 3),
        "max_warm_concurrency": int(np.max(warm_concurrency)),
        "min_warm_concurrency": int(np.min(warm_concurrency)),
        "avg_required_peak_concurrency": round(float(np.mean(c_req_arr)), 3),
        "avg_idle_warm_concurrency": round(float(np.mean(idle_conc_arr)), 3),
        "total_warm_capacity_minutes": round(total_warm_conc_mins, 2),
        "total_idle_capacity_minutes": round(total_idle_conc_mins, 2),
        "capacity_utilization_pct": round(utilization_pct, 2),
        "total_concurrency_shortfall": int(np.sum(shortfall_arr)),
        "total_throttled_concurrency": int(np.sum(throttled_conc_arr)),
    }
    return trace_df, summary


def run_scaling_simulation(
    eval_df: pd.DataFrame,
    config: Optional[SimulationConfig] = None,
    prediction_col: str = "predicted_invocations",
) -> Dict[str, Any]:
    """
    Run a causal discrete-time scaling simulation comparing Fixed, Reactive, and Predictive
    concurrency management policies.

     Causality / No-Lookahead Guarantees:
    ------------------------------------
    Each row `i` in `eval_df` represents decision time `t_i`, where:
    - `invocations` and `avg_duration_ms` are observed at `t_i`.
    - `prediction_col` is the forecast issued at `t_i` for target window `T_i = t_i + h`.
    - `target_invocations` is the actual demand that arrives at future window `T_i = t_i + h`.

    Therefore, for evaluation target window `T_i` (indexed by `i`):
    1. Actual demand arriving in window `T_i` is `target_invocations[i]`.
    2. Predictive policy sizes warm capacity for window `T_i` using `prediction_col[i]`
       and `avg_duration_ms[i]` (both strictly known at `t_i = T_i - h`).
    3. Reactive policy has NO forecast for `T_i`; at the start of `T_i`, its most recent
       completed observation is window `T_{i - delay}`, so it sizes capacity from actual
       demand observed in `T_{i - delay}`!

    Parameters
    ----------
    eval_df : pd.DataFrame
        DataFrame produced by `engineer_features` / `predict_workload_demand` containing
        'timestamp', 'invocations', 'avg_duration_ms', `prediction_col`, and optionally
        'target_invocations' and 'target_timestamp'.
    config : SimulationConfig, optional
        Simulator configuration.
    prediction_col : str, default="predicted_invocations"
        Column containing the causal demand forecast issued h steps ahead.

    Returns
    -------
    dict
        Dictionary with:
        - 'summaries': Dict mapping policy name ('fixed', 'reactive', 'predictive') to metrics
        - 'comparison_table': List of summary dicts for tabular display
        - 'timeline_df': Combined window-by-window DataFrame across all three policies
        - 'traces': Dict of individual policy DataFrames
        - 'config': Dict of simulation parameters used
        - 'assumptions_note': Explicit description of cold-start proxy assumptions
    """
    if eval_df is None or eval_df.empty:
        raise RecommendationInputError("Cannot run scaling simulation on an empty DataFrame.")

    cfg = config or SimulationConfig()
    cfg.validate()
    rec_cfg = cfg.to_recommendation_config()

    df = eval_df.copy().reset_index(drop=True)
    if prediction_col not in df.columns:
        raise RecommendationInputError(f"Column '{prediction_col}' not found in eval_df.")

    # Align target window actuals: if 'target_invocations' is present and non-null, evaluate on target windows T_i
    if "target_invocations" in df.columns and df["target_invocations"].notna().any():
        df = df.dropna(subset=["target_invocations"]).reset_index(drop=True)
        actual_inv = df["target_invocations"].to_numpy(dtype=float)
        # Actual duration in target window T_i (shifted by horizon_steps if available, else current)
        h = int(cfg.horizon_steps)
        shifted_dur = df["avg_duration_ms"].shift(-h)
        actual_dur = shifted_dur.ffill().bfill().to_numpy(dtype=float)
        eval_timestamps = (
            df["target_timestamp"]
            if "target_timestamp" in df.columns and df["target_timestamp"].notna().all()
            else df["timestamp"]
        )
        shifted_regime = (
            df["regime"].shift(-h).ffill().bfill()
            if "regime" in df.columns
            else pd.Series(["custom"] * len(df))
        )
    else:
        actual_inv = df["invocations"].to_numpy(dtype=float)
        actual_dur = df["avg_duration_ms"].to_numpy(dtype=float)
        eval_timestamps = df["timestamp"]
        shifted_regime = (
            df["regime"] if "regime" in df.columns else pd.Series(["custom"] * len(df))
        )

    n = len(df)
    if n == 0:
        raise RecommendationInputError("No valid evaluation rows available after target alignment.")

    min_c = int(cfg.min_concurrency)
    max_c = int(cfg.max_concurrency)

    # --- POLICY A: FIXED CAPACITY ---
    if cfg.fixed_concurrency is not None:
        fixed_level = int(np.clip(int(cfg.fixed_concurrency), min_c, max_c))
    else:
        # Default fixed capacity: static provisioning sized to 75th percentile of causal L_avg * safety_factor
        obs_l_avg = (df["invocations"].to_numpy(dtype=float) / cfg.window_seconds) * (
            df["avg_duration_ms"].to_numpy(dtype=float) / 1000.0
        )
        default_fixed = int(math.ceil(float(np.percentile(obs_l_avg, 75)) * cfg.safety_factor))
        fixed_level = int(np.clip(max(default_fixed, min_c), min_c, max_c))

    fixed_warm = np.full(n, fixed_level, dtype=int)

    # --- POLICY B: REACTIVE CAPACITY (No Look-Ahead) ---
    # At target window i, reactive policy only knows actual demand from window (i - delay)
    delay = int(cfg.reactive_delay_windows)
    reactive_warm = np.zeros(n, dtype=int)
    react_cur: Optional[int] = None
    react_streak: int = 0

    for i in range(n):
        obs_idx = i - delay
        if obs_idx < 0:
            # Before first delayed target window completes, use causal observation at t_0
            observed_inv = float(df.loc[0, "invocations"])
            observed_dur = float(df.loc[0, "avg_duration_ms"])
        else:
            observed_inv = float(actual_inv[obs_idx])
            observed_dur = float(actual_dur[obs_idx])

        # Reactive policy reacts strictly to observed demand without forecast burst look-ahead
        react_cfg = ConcurrencyRecommendationConfig(
            window_seconds=cfg.window_seconds,
            horizon_steps=1,
            safety_factor=cfg.safety_factor,
            min_concurrency=min_c,
            max_concurrency=max_c,
            enable_burst_adjustment=False,
            scale_down_cooldown_windows=cfg.scale_down_cooldown_windows,
            hysteresis_deadband=cfg.hysteresis_deadband,
            max_scale_down_fraction=cfg.max_scale_down_fraction,
        )
        step_res = recommend_concurrency_step(
            predicted_invocations=observed_inv,
            avg_duration_ms=observed_dur,
            config=react_cfg,
            current_concurrency=react_cur,
            low_demand_streak=react_streak,
            rolling_std_invocations=0.0,
            growth_rate=0.0,
        )
        react_cur = step_res.recommended_concurrency
        react_streak = step_res.low_demand_streak
        reactive_warm[i] = react_cur

    # --- POLICY C: PREDICTIVE CAPACITY (Causal Forecast issued at t_i = T_i - h) ---
    predictive_warm = np.zeros(n, dtype=int)
    pred_cur: Optional[int] = None
    pred_streak: int = 0
    has_std = "Rolling_Std_5" in df.columns
    has_growth = "growth_rate_1" in df.columns

    for i in range(n):
        # Strictly causal inputs available at decision time t_i = T_i - h
        forecast_inv = float(df.loc[i, prediction_col])
        causal_dur = float(df.loc[i, "avg_duration_ms"])
        causal_std = float(df.loc[i, "Rolling_Std_5"]) if has_std else 0.0
        causal_growth = float(df.loc[i, "growth_rate_1"]) if has_growth else 0.0

        step_res = recommend_concurrency_step(
            predicted_invocations=forecast_inv,
            avg_duration_ms=causal_dur,
            config=rec_cfg,
            current_concurrency=pred_cur,
            low_demand_streak=pred_streak,
            rolling_std_invocations=causal_std,
            growth_rate=causal_growth,
        )
        pred_cur = step_res.recommended_concurrency
        pred_streak = step_res.low_demand_streak
        predictive_warm[i] = pred_cur

    fixed_trace, fixed_summary = _evaluate_policy_trace(
        "fixed", eval_timestamps, shifted_regime, actual_inv, actual_dur, fixed_warm, cfg
    )
    reactive_trace, reactive_summary = _evaluate_policy_trace(
        "reactive", eval_timestamps, shifted_regime, actual_inv, actual_dur, reactive_warm, cfg
    )
    predictive_trace, predictive_summary = _evaluate_policy_trace(
        "predictive", eval_timestamps, shifted_regime, actual_inv, actual_dur, predictive_warm, cfg
    )

    timeline_df = pd.DataFrame(
        {
            "timestamp": eval_timestamps.astype(str).to_numpy(),
            "regime": shifted_regime.to_numpy(),
            "actual_invocations": actual_inv,
            "predicted_invocations": df[prediction_col].to_numpy(dtype=float),
            "actual_duration_ms": actual_dur,
            "required_peak_concurrency": predictive_trace["required_peak_concurrency"].to_numpy(),
            "fixed_warm_concurrency": fixed_warm,
            "reactive_warm_concurrency": reactive_warm,
            "predictive_warm_concurrency": predictive_warm,
            "fixed_cold_sandboxes": fixed_trace["cold_start_sandboxes"].to_numpy(),
            "reactive_cold_sandboxes": reactive_trace["cold_start_sandboxes"].to_numpy(),
            "predictive_cold_sandboxes": predictive_trace["cold_start_sandboxes"].to_numpy(),
            "fixed_cold_invocations": fixed_trace["cold_exposed_invocations"].to_numpy(),
            "reactive_cold_invocations": reactive_trace["cold_exposed_invocations"].to_numpy(),
            "predictive_cold_invocations": predictive_trace["cold_exposed_invocations"].to_numpy(),
            "fixed_idle_concurrency": fixed_trace["idle_warm_concurrency"].to_numpy(),
            "reactive_idle_concurrency": reactive_trace["idle_warm_concurrency"].to_numpy(),
            "predictive_idle_concurrency": predictive_trace["idle_warm_concurrency"].to_numpy(),
        }
    )

    return {
        "summaries": {
            "fixed": fixed_summary,
            "reactive": reactive_summary,
            "predictive": predictive_summary,
        },
        "comparison_table": [fixed_summary, reactive_summary, predictive_summary],
        "timeline_df": timeline_df,
        "traces": {
            "fixed": fixed_trace,
            "reactive": reactive_trace,
            "predictive": predictive_trace,
        },
        "config": {
            **asdict(cfg),
            "resolved_fixed_concurrency": fixed_level,
        },
        "assumptions_note": SIMULATOR_ASSUMPTIONS_NOTE,
    }
