"""
Concurrency Recommendation Engine (Feature 4).

Computes bounded, hysteresis-stabilized serverless warm-concurrency recommendations
from demand forecasts using Little's Law:

    L_avg = lambda * d
          = (predicted_invocations / window_seconds) * (avg_duration_ms / 1000.0)

Key Distinction — Average vs. Peak Concurrency:
-----------------------------------------------
Little's Law yields the *time-averaged* number of concurrent executions over a window W.
However, real arrivals within a 60-second window are rarely uniform: Poisson clumpiness
or sub-minute micro-bursts cause instantaneous peak concurrency to exceed L_avg.
Therefore, this engine explicitly separates:
1. `littles_law_avg_concurrency` (L_avg): Pure time-average concurrency estimate.
2. `burst_buffer_concurrency`: Optional allowance derived from Poisson arrival variance
   and recent rolling standard deviation / growth momentum.
3. `estimated_peak_concurrency`: L_avg * safety_factor + burst_buffer_concurrency.
4. `recommended_concurrency`: Bounded integer recommendation in [min_concurrency, max_concurrency]
   after applying fast scale-up and conservative hysteresis/cooldown scale-down rules.

NOTE: This module is a pure decision-support recommender and never modifies live cloud resources.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


class RecommendationInputError(ValueError):
    """Raised when inputs or configuration bounds for concurrency recommendation are invalid."""


@dataclass
class ConcurrencyRecommendationConfig:
    """Configuration parameters for the concurrency recommendation engine."""

    window_seconds: float = 60.0
    horizon_steps: int = 1
    safety_factor: float = 1.25
    min_concurrency: int = 1
    max_concurrency: int = 50
    enable_burst_adjustment: bool = True
    burst_std_multiplier: float = 1.0
    scale_down_cooldown_windows: int = 3
    hysteresis_deadband: int = 1
    max_scale_down_fraction: float = 0.35

    def validate(self) -> None:
        """Validate all configuration parameters against missing, infinite, or illogical values."""
        if (
            self.window_seconds is None
            or not np.isfinite(self.window_seconds)
            or self.window_seconds <= 0
        ):
            raise RecommendationInputError(
                f"window_seconds must be a finite positive number, got {self.window_seconds}."
            )
        if (
            self.horizon_steps is None
            or isinstance(self.horizon_steps, bool)
            or int(self.horizon_steps) < 1
        ):
            raise RecommendationInputError(
                f"horizon_steps must be an integer >= 1, got {self.horizon_steps}."
            )
        if (
            self.safety_factor is None
            or not np.isfinite(self.safety_factor)
            or self.safety_factor <= 0
        ):
            raise RecommendationInputError(
                f"safety_factor must be a finite positive number, got {self.safety_factor}."
            )
        if (
            self.min_concurrency is None
            or isinstance(self.min_concurrency, bool)
            or not np.isfinite(self.min_concurrency)
            or int(self.min_concurrency) < 0
        ):
            raise RecommendationInputError(
                f"min_concurrency must be a non-negative integer, got {self.min_concurrency}."
            )
        if (
            self.max_concurrency is None
            or isinstance(self.max_concurrency, bool)
            or not np.isfinite(self.max_concurrency)
            or int(self.max_concurrency) < 1
        ):
            raise RecommendationInputError(
                f"max_concurrency must be a positive integer >= 1, got {self.max_concurrency}."
            )
        if int(self.min_concurrency) > int(self.max_concurrency):
            raise RecommendationInputError(
                f"min_concurrency ({self.min_concurrency}) cannot exceed "
                f"max_concurrency ({self.max_concurrency})."
            )
        if (
            self.burst_std_multiplier is None
            or not np.isfinite(self.burst_std_multiplier)
            or self.burst_std_multiplier < 0
        ):
            raise RecommendationInputError(
                f"burst_std_multiplier must be finite and >= 0, got {self.burst_std_multiplier}."
            )
        if (
            self.scale_down_cooldown_windows is None
            or int(self.scale_down_cooldown_windows) < 0
        ):
            raise RecommendationInputError(
                "scale_down_cooldown_windows must be a non-negative integer."
            )
        if self.hysteresis_deadband is None or int(self.hysteresis_deadband) < 0:
            raise RecommendationInputError("hysteresis_deadband must be a non-negative integer.")
        if (
            self.max_scale_down_fraction is None
            or not np.isfinite(self.max_scale_down_fraction)
            or not (0.0 < self.max_scale_down_fraction <= 1.0)
        ):
            raise RecommendationInputError(
                "max_scale_down_fraction must be in (0.0, 1.0], "
                f"got {self.max_scale_down_fraction}."
            )


@dataclass
class ConcurrencyRecommendationResult:
    """Structured output and audit metadata from a single concurrency recommendation step."""

    recommended_concurrency: int
    unbounded_target_concurrency: int
    littles_law_avg_concurrency: float
    estimated_peak_concurrency: float
    burst_buffer_concurrency: float
    predicted_arrival_rate_rps: float
    predicted_invocations: float
    avg_duration_seconds: float
    safety_factor: float
    min_concurrency: int
    max_concurrency: int
    horizon_steps: int
    scaling_action: str
    reason: str
    low_demand_streak: int
    clamped_by_bounds: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _validate_numeric_input(name: str, value: Any, allow_zero: bool = True) -> float:
    """Ensure a numeric input is not None, boolean, NaN, infinite, or negative."""
    if value is None or isinstance(value, bool):
        raise RecommendationInputError(f"Parameter '{name}' cannot be None or boolean.")
    try:
        val = float(value)
    except (TypeError, ValueError) as exc:
        raise RecommendationInputError(f"Parameter '{name}' must be numeric, got {value!r}.") from exc

    if not np.isfinite(val):
        raise RecommendationInputError(f"Parameter '{name}' must be finite (got {val}).")
    if allow_zero and val < 0.0:
        raise RecommendationInputError(f"Parameter '{name}' cannot be negative (got {val}).")
    if not allow_zero and val <= 0.0:
        raise RecommendationInputError(f"Parameter '{name}' must be strictly positive (got {val}).")
    return val


def recommend_concurrency_step(
    predicted_invocations: float,
    avg_duration_ms: float,
    config: Optional[ConcurrencyRecommendationConfig] = None,
    current_concurrency: Optional[int] = None,
    low_demand_streak: int = 0,
    rolling_std_invocations: float = 0.0,
    growth_rate: float = 0.0,
) -> ConcurrencyRecommendationResult:
    """
    Calculate a single-window warm concurrency recommendation with Little's Law,
    burst adjustment, capacity bounds, and asymmetric scale-up/scale-down hysteresis.

    Parameters
    ----------
    predicted_invocations : float
        Forecasted number of function invocations in the target window (>= 0).
    avg_duration_ms : float
        Expected average execution duration in milliseconds (> 0).
    config : ConcurrencyRecommendationConfig, optional
        Engine configuration. Uses default configuration if None.
    current_concurrency : int, optional
        Currently provisioned warm concurrency prior to this decision. If None,
        stateless sizing is performed without scale-down hysteresis.
    low_demand_streak : int, default=0
        Number of consecutive preceding windows where desired concurrency was below
        `current_concurrency`.
    rolling_std_invocations : float, default=0.0
        Recent rolling standard deviation of window invocations (for burst buffering).
    growth_rate : float, default=0.0
        Recent relative invocation growth rate (e.g. (N_t - N_{t-1}) / max(N_{t-1}, 1)).

    Returns
    -------
    ConcurrencyRecommendationResult
        Recommended concurrency and transparent explanation metadata.
    """
    cfg = config or ConcurrencyRecommendationConfig()
    cfg.validate()

    pred_inv = _validate_numeric_input("predicted_invocations", predicted_invocations, allow_zero=True)
    dur_ms = _validate_numeric_input("avg_duration_ms", avg_duration_ms, allow_zero=False)
    std_inv = _validate_numeric_input(
        "rolling_std_invocations", rolling_std_invocations, allow_zero=True
    )

    if growth_rate is None or isinstance(growth_rate, bool) or not np.isfinite(float(growth_rate)):
        raise RecommendationInputError(f"Parameter 'growth_rate' must be finite, got {growth_rate!r}.")
    growth_val = float(growth_rate)

    if current_concurrency is not None:
        cur_val = _validate_numeric_input("current_concurrency", current_concurrency, allow_zero=True)
        cur_conc: Optional[int] = int(round(cur_val))
    else:
        cur_conc = None

    if low_demand_streak is None or int(low_demand_streak) < 0:
        raise RecommendationInputError("low_demand_streak must be a non-negative integer.")
    streak = int(low_demand_streak)

    # 1. Little's Law average concurrency: L_avg = lambda * d
    arrival_rate_rps = pred_inv / cfg.window_seconds
    duration_seconds = dur_ms / 1000.0
    littles_avg = arrival_rate_rps * duration_seconds

    # 2. Optional burst-aware buffer to account for intra-window clumpiness and sudden ramps
    burst_buffer = 0.0
    if cfg.enable_burst_adjustment and pred_inv > 0:
        # Convert rolling invocation std into concurrency units
        std_concurrency = (std_inv / cfg.window_seconds) * duration_seconds
        # Sub-minute Poisson clumpiness allowance: sqrt(L_avg) * 0.35
        poisson_clump_allowance = 0.35 * math.sqrt(max(littles_avg, 0.0))
        # Positive growth momentum boost (capped at +50% of L_avg)
        momentum_boost = littles_avg * min(max(growth_val, 0.0) * 0.35, 0.50)
        burst_buffer = cfg.burst_std_multiplier * (
            std_concurrency + poisson_clump_allowance + momentum_boost
        )

    # 3. Estimated peak concurrency requirement before integer rounding & bounds
    estimated_peak = (littles_avg * cfg.safety_factor) + burst_buffer
    unbounded_target = int(math.ceil(estimated_peak)) if estimated_peak > 0 else 0

    # 4. Apply asymmetric hysteresis (fast scale-up, conservative scale-down)
    min_c = int(cfg.min_concurrency)
    max_c = int(cfg.max_concurrency)
    bounded_desired = int(np.clip(unbounded_target, min_c, max_c))

    if cur_conc is None:
        recommended = bounded_desired
        new_streak = 0
        scaling_action = "initialize"
        reason = (
            f"Initial sizing from Little's Law avg={littles_avg:.2f}, "
            f"safety={cfg.safety_factor:.2f}x, burst_buffer={burst_buffer:.2f}."
        )
    elif bounded_desired > cur_conc:
        # Fast scale-up: immediately match bounded desired capacity
        recommended = bounded_desired
        new_streak = 0
        scaling_action = "scale_up"
        reason = (
            f"Fast scale-up from {cur_conc} to {recommended} "
            f"(desired={bounded_desired} > current={cur_conc})."
        )
    elif bounded_desired < cur_conc:
        gap = cur_conc - bounded_desired
        if gap <= int(cfg.hysteresis_deadband):
            recommended = int(np.clip(cur_conc, min_c, max_c))
            new_streak = streak + 1
            scaling_action = "hold_hysteresis"
            reason = (
                f"Held at {recommended}: reduction gap ({gap}) is within "
                f"hysteresis deadband ({cfg.hysteresis_deadband})."
            )
        else:
            new_streak = streak + 1
            if new_streak < int(cfg.scale_down_cooldown_windows):
                recommended = int(np.clip(cur_conc, min_c, max_c))
                scaling_action = "hold_cooldown"
                reason = (
                    f"Held at {recommended}: sustained low demand window "
                    f"{new_streak}/{cfg.scale_down_cooldown_windows} before scale-down."
                )
            else:
                # Conservative step-down limited by max_scale_down_fraction
                max_drop = max(1, int(math.ceil(cur_conc * cfg.max_scale_down_fraction)))
                stepped_down = max(bounded_desired, cur_conc - max_drop)
                recommended = int(np.clip(stepped_down, min_c, max_c))
                scaling_action = "scale_down"
                reason = (
                    f"Conservative scale-down from {cur_conc} to {recommended} "
                    f"after {new_streak} sustained low-demand windows (desired={bounded_desired})."
                )
    else:
        recommended = bounded_desired
        new_streak = 0
        scaling_action = "hold_steady"
        reason = f"Maintained steady concurrency at {recommended}."

    if unbounded_target < min_c:
        clamped_by = "min_concurrency"
    elif unbounded_target > max_c:
        clamped_by = "max_concurrency"
    else:
        clamped_by = "none"

    return ConcurrencyRecommendationResult(
        recommended_concurrency=recommended,
        unbounded_target_concurrency=unbounded_target,
        littles_law_avg_concurrency=round(float(littles_avg), 4),
        estimated_peak_concurrency=round(float(estimated_peak), 4),
        burst_buffer_concurrency=round(float(burst_buffer), 4),
        predicted_arrival_rate_rps=round(float(arrival_rate_rps), 4),
        predicted_invocations=round(float(pred_inv), 2),
        avg_duration_seconds=round(float(duration_seconds), 4),
        safety_factor=float(cfg.safety_factor),
        min_concurrency=min_c,
        max_concurrency=max_c,
        horizon_steps=int(cfg.horizon_steps),
        scaling_action=scaling_action,
        reason=reason,
        low_demand_streak=new_streak,
        clamped_by_bounds=clamped_by,
    )


def recommend_concurrency_series(
    df: pd.DataFrame,
    prediction_col: str = "predicted_invocations",
    duration_col: str = "avg_duration_ms",
    config: Optional[ConcurrencyRecommendationConfig] = None,
    initial_concurrency: Optional[int] = None,
) -> pd.DataFrame:
    """
    Generate a chronological series of concurrency recommendations across a DataFrame.

    Preserves causal state transitions (`current_concurrency` and `low_demand_streak`)
    from window t-1 to window t.
    """
    if df is None or df.empty:
        raise RecommendationInputError("Input DataFrame for recommend_concurrency_series is empty.")
    if prediction_col not in df.columns:
        raise RecommendationInputError(f"Missing prediction column '{prediction_col}' in DataFrame.")
    if duration_col not in df.columns:
        raise RecommendationInputError(f"Missing duration column '{duration_col}' in DataFrame.")

    cfg = config or ConcurrencyRecommendationConfig()
    cfg.validate()

    out = df.copy().reset_index(drop=True)
    has_std = "Rolling_Std_5" in out.columns
    has_growth = "growth_rate_1" in out.columns

    cur_conc: Optional[int] = initial_concurrency
    streak: int = 0

    records: List[Dict[str, Any]] = []
    for idx, row in out.iterrows():
        std_val = float(row["Rolling_Std_5"]) if has_std and pd.notna(row["Rolling_Std_5"]) else 0.0
        growth_val = (
            float(row["growth_rate_1"]) if has_growth and pd.notna(row["growth_rate_1"]) else 0.0
        )

        # Notice: at decision time t, we use duration available at decision time (e.g. duration_rolling_mean_5 or avg_duration_ms)
        dur_val = float(row[duration_col])
        pred_val = float(row[prediction_col])

        res = recommend_concurrency_step(
            predicted_invocations=pred_val,
            avg_duration_ms=dur_val,
            config=cfg,
            current_concurrency=cur_conc,
            low_demand_streak=streak,
            rolling_std_invocations=std_val,
            growth_rate=growth_val,
        )
        cur_conc = res.recommended_concurrency
        streak = res.low_demand_streak
        records.append(res.to_dict())

    rec_df = pd.DataFrame(records)
    for col in rec_df.columns:
        out[col] = rec_df[col]
    return out
