"""
Automated tests for the Little's Law Concurrency Recommendation Engine,
Capacity Bounds, Invalid Inputs, and Scale-Up/Scale-Down Hysteresis (Feature 4).
"""

from __future__ import annotations

import math

import pytest

from src.recommend_concurrency import (
    ConcurrencyRecommendationConfig,
    RecommendationInputError,
    recommend_concurrency_step,
)


def test_littles_law_exact_calculation() -> None:
    """
    Verify Little's Law calculation:
    120 invocations in 60s -> arrival rate lambda = 2.0 req/s.
    avg_duration_ms = 500ms -> d = 0.5s.
    L_avg = 2.0 * 0.5 = 1.0 concurrent execution.
    With safety_factor=1.5 and burst adjustment disabled -> ceil(1.5) = 2 units.
    """
    cfg = ConcurrencyRecommendationConfig(
        window_seconds=60.0,
        safety_factor=1.5,
        min_concurrency=1,
        max_concurrency=20,
        enable_burst_adjustment=False,
    )
    res = recommend_concurrency_step(
        predicted_invocations=120.0,
        avg_duration_ms=500.0,
        config=cfg,
    )
    assert math.isclose(res.predicted_arrival_rate_rps, 2.0)
    assert math.isclose(res.avg_duration_seconds, 0.5)
    assert math.isclose(res.littles_law_avg_concurrency, 1.0)
    assert math.isclose(res.estimated_peak_concurrency, 1.5)
    assert res.recommended_concurrency == 2


def test_capacity_bounds_enforcement() -> None:
    cfg = ConcurrencyRecommendationConfig(
        window_seconds=60.0,
        safety_factor=1.2,
        min_concurrency=3,
        max_concurrency=10,
        enable_burst_adjustment=False,
    )

    # Zero demand should clamp to min_concurrency = 3
    low_res = recommend_concurrency_step(predicted_invocations=0.0, avg_duration_ms=200.0, config=cfg)
    assert low_res.recommended_concurrency == 3
    assert low_res.clamped_by_bounds == "min_concurrency"

    # Huge demand should clamp to max_concurrency = 10
    high_res = recommend_concurrency_step(
        predicted_invocations=6000.0, avg_duration_ms=500.0, config=cfg
    )
    assert high_res.recommended_concurrency == 10
    assert high_res.clamped_by_bounds == "max_concurrency"


def test_fast_scale_up_and_conservative_scale_down_hysteresis() -> None:
    cfg = ConcurrencyRecommendationConfig(
        window_seconds=60.0,
        safety_factor=1.0,
        min_concurrency=1,
        max_concurrency=50,
        enable_burst_adjustment=False,
        scale_down_cooldown_windows=3,
        hysteresis_deadband=1,
        max_scale_down_fraction=0.50,
    )

    # 1. Fast scale-up: from current=2 to desired=10 happens in a single step
    up_res = recommend_concurrency_step(
        predicted_invocations=1200.0,  # 20 rps * 0.5s = 10 units
        avg_duration_ms=500.0,
        config=cfg,
        current_concurrency=2,
        low_demand_streak=0,
    )
    assert up_res.recommended_concurrency == 10
    assert up_res.scaling_action == "scale_up"
    assert up_res.low_demand_streak == 0

    # 2. Hysteresis deadband: desired=9 (gap=1 <= deadband=1) holds at 10
    deadband_res = recommend_concurrency_step(
        predicted_invocations=1080.0,  # 18 rps * 0.5s = 9 units
        avg_duration_ms=500.0,
        config=cfg,
        current_concurrency=10,
        low_demand_streak=0,
    )
    assert deadband_res.recommended_concurrency == 10
    assert deadband_res.scaling_action == "hold_hysteresis"

    # 3. Cooldown protection: desired=2 when current=10
    # Window 1 of low demand (streak becomes 1 < 3) -> holds at 10
    c1 = recommend_concurrency_step(
        predicted_invocations=240.0,  # 4 rps * 0.5s = 2 units
        avg_duration_ms=500.0,
        config=cfg,
        current_concurrency=10,
        low_demand_streak=0,
    )
    assert c1.recommended_concurrency == 10
    assert c1.scaling_action == "hold_cooldown"
    assert c1.low_demand_streak == 1

    # Window 2 of low demand (streak becomes 2 < 3) -> holds at 10
    c2 = recommend_concurrency_step(
        predicted_invocations=240.0,
        avg_duration_ms=500.0,
        config=cfg,
        current_concurrency=c1.recommended_concurrency,
        low_demand_streak=c1.low_demand_streak,
    )
    assert c2.recommended_concurrency == 10
    assert c2.scaling_action == "hold_cooldown"
    assert c2.low_demand_streak == 2

    # Window 3 of low demand (streak reaches 3 == cooldown) -> scales down by at most 50% (10 -> 5)
    c3 = recommend_concurrency_step(
        predicted_invocations=240.0,
        avg_duration_ms=500.0,
        config=cfg,
        current_concurrency=c2.recommended_concurrency,
        low_demand_streak=c2.low_demand_streak,
    )
    assert c3.recommended_concurrency == 5
    assert c3.scaling_action == "scale_down"
    assert c3.low_demand_streak == 3


@pytest.mark.parametrize(
    "pred_inv,dur_ms,min_c,max_c",
    [
        (-10.0, 200.0, 1, 10),         # negative invocations
        (float("nan"), 200.0, 1, 10),  # NaN invocations
        (float("inf"), 200.0, 1, 10),  # infinite invocations
        (100.0, 0.0, 1, 10),           # zero duration
        (100.0, -50.0, 1, 10),         # negative duration
        (100.0, float("nan"), 1, 10),  # NaN duration
        (100.0, 200.0, 15, 10),        # min_concurrency > max_concurrency
        (100.0, 200.0, -1, 10),        # negative min_concurrency
    ],
)
def test_invalid_inputs_rejected(
    pred_inv: float, dur_ms: float, min_c: int, max_c: int
) -> None:
    cfg = ConcurrencyRecommendationConfig(min_concurrency=min_c, max_concurrency=max_c)
    with pytest.raises(RecommendationInputError):
        recommend_concurrency_step(
            predicted_invocations=pred_inv,
            avg_duration_ms=dur_ms,
            config=cfg,
        )
