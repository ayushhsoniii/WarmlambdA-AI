"""
Automated tests for Workload Telemetry Generation, Validation, Aggregation,
Causal Feature Engineering, and Chronological Splitting (Features 1 & 2).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.generate_workload import (
    WorkloadValidationError,
    generate_synthetic_workload,
    load_and_validate_workload,
)
from src.preprocess import (
    FEATURE_COLUMNS,
    aggregate_time_windows,
    chronological_split,
    engineer_features,
)


def test_reproducible_workload_generator(tmp_path: Path) -> None:
    """Generator with identical seed must produce identical telemetry and cover all regimes."""
    csv_path = tmp_path / "sample_workload.csv"
    df1 = generate_synthetic_workload(n_minutes=720, seed=123, output_path=csv_path)
    df2 = generate_synthetic_workload(n_minutes=720, seed=123)

    assert csv_path.exists()
    assert len(df1) == 720
    pd.testing.assert_frame_equal(df1, df2)

    expected_regimes = {"quiet", "regular", "gradual_ramp", "periodic", "burst"}
    assert expected_regimes.issubset(set(df1["regime"].unique()))
    assert (df1["invocations"] >= 0).all()
    assert (df1["avg_duration_ms"] > 0).all()


def test_csv_validation_rejects_missing_columns() -> None:
    bad_df = pd.DataFrame({"timestamp": ["2026-03-01 00:00:00"], "invocations": [10]})
    with pytest.raises(WorkloadValidationError, match="Missing required column"):
        load_and_validate_workload(bad_df)


def test_csv_validation_rejects_missing_and_invalid_timestamps() -> None:
    df_null_ts = pd.DataFrame(
        {
            "timestamp": ["2026-03-01 00:00:00", None],
            "invocations": [10, 20],
            "avg_duration_ms": [200.0, 210.0],
        }
    )
    with pytest.raises(WorkloadValidationError, match="missing"):
        load_and_validate_workload(df_null_ts)

    df_bad_ts = pd.DataFrame(
        {
            "timestamp": ["2026-03-01 00:00:00", "not-a-timestamp"],
            "invocations": [10, 20],
            "avg_duration_ms": [200.0, 210.0],
        }
    )
    with pytest.raises(WorkloadValidationError, match="Invalid timestamp"):
        load_and_validate_workload(df_bad_ts)


def test_csv_validation_rejects_duplicate_timestamps() -> None:
    df_dup = pd.DataFrame(
        {
            "timestamp": ["2026-03-01 00:00:00", "2026-03-01 00:00:00"],
            "invocations": [15, 20],
            "avg_duration_ms": [180.0, 190.0],
        }
    )
    with pytest.raises(WorkloadValidationError, match="Duplicate timestamps"):
        load_and_validate_workload(df_dup)


def test_csv_validation_rejects_unsorted_timestamps() -> None:
    df_unsorted = pd.DataFrame(
        {
            "timestamp": ["2026-03-01 00:02:00", "2026-03-01 00:01:00"],
            "invocations": [15, 20],
            "avg_duration_ms": [180.0, 190.0],
        }
    )
    with pytest.raises(WorkloadValidationError, match="chronological order"):
        load_and_validate_workload(df_unsorted, require_sorted=True)


def test_csv_validation_rejects_negative_or_non_positive_values() -> None:
    df_neg_inv = pd.DataFrame(
        {
            "timestamp": ["2026-03-01 00:00:00", "2026-03-01 00:01:00"],
            "invocations": [10, -5],
            "avg_duration_ms": [200.0, 200.0],
        }
    )
    with pytest.raises(WorkloadValidationError, match="negative"):
        load_and_validate_workload(df_neg_inv)

    df_zero_dur = pd.DataFrame(
        {
            "timestamp": ["2026-03-01 00:00:00", "2026-03-01 00:01:00"],
            "invocations": [10, 5],
            "avg_duration_ms": [200.0, 0.0],
        }
    )
    with pytest.raises(WorkloadValidationError, match="strictly positive"):
        load_and_validate_workload(df_zero_dur)


def test_time_window_aggregation() -> None:
    df = generate_synthetic_workload(n_minutes=60, seed=7)
    agg_5m = aggregate_time_windows(df, window_size="5min")
    assert len(agg_5m) == 12
    assert np.isclose(agg_5m["invocations"].sum(), df["invocations"].sum())


def test_feature_and_target_alignment_and_zero_leakage() -> None:
    """
    Verify that:
    1. Target at row t equals invocations at t + horizon_steps.
    2. Modifying future invocations after index t_cutoff has ZERO effect on engineered
       features at or before t_cutoff (strictly causal feature engineering).
    """
    raw_df = generate_synthetic_workload(n_minutes=120, seed=99)
    agg_df = aggregate_time_windows(raw_df, window_size="1min")

    horizon = 3
    feat_df = engineer_features(
        agg_df, horizon_steps=horizon, window_size="1min", drop_na_target=True, drop_na_features=True
    )

    # Check alignment on first row (which corresponds to index 15 of agg_df due to 15-step lag)
    first_ts = feat_df.loc[0, "timestamp"]
    orig_idx = int(agg_df.index[agg_df["timestamp"] == first_ts][0])
    assert feat_df.loc[0, "lag_1"] == agg_df.loc[orig_idx - 1, "invocations"]
    assert feat_df.loc[0, "lag_15"] == agg_df.loc[orig_idx - 15, "invocations"]
    assert feat_df.loc[0, "target_invocations"] == agg_df.loc[orig_idx + horizon, "invocations"]

    # Leakage test: mutate future observations after index 60 and verify features at index <= 60 are unchanged
    mutated_agg = agg_df.copy()
    mutated_agg.loc[61:, "invocations"] = mutated_agg.loc[61:, "invocations"] * 100.0 + 9999.0
    mutated_agg.loc[61:, "avg_duration_ms"] = 1500.0

    feat_orig = engineer_features(
        agg_df, horizon_steps=1, drop_na_target=False, drop_na_features=True
    )
    feat_mut = engineer_features(
        mutated_agg, horizon_steps=1, drop_na_target=False, drop_na_features=True
    )

    cutoff_ts = agg_df.loc[60, "timestamp"]
    orig_before = feat_orig[feat_orig["timestamp"] <= cutoff_ts][FEATURE_COLUMNS]
    mut_before = feat_mut[feat_mut["timestamp"] <= cutoff_ts][FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(orig_before, mut_before)


def test_chronological_split_preserves_order() -> None:
    raw_df = generate_synthetic_workload(n_minutes=200, seed=11)
    feat_df = engineer_features(raw_df, horizon_steps=1)
    train_df, val_df, test_df = chronological_split(feat_df, 0.70, 0.15, 0.15)

    assert len(train_df) + len(val_df) + len(test_df) == len(feat_df)
    assert train_df["timestamp"].max() < val_df["timestamp"].min()
    assert val_df["timestamp"].max() < test_df["timestamp"].min()
