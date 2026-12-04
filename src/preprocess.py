"""
Data Preprocessing and Causal Feature Engineering (Feature 2).

Provides:
1. Configurable time-window aggregation (defaulting to 1-minute buckets).
2. Strictly causal feature engineering using only observations at or before time t:
   - Current and lagged invocation counts
   - Rolling means, standard deviations, extrema
   - Traffic growth rates, first differences, and momentum/acceleration
   - Execution duration statistics and instantaneous Little's Law concurrency
   - Cyclical time-of-day encodings
3. Target construction for future horizon t + h without look-ahead bias.
4. Chronological train / validation / test splitting without shuffling.
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Union

import numpy as np
import pandas as pd

from src.generate_workload import load_and_validate_workload


FEATURE_COLUMNS: List[str] = [
    "invocations",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_5",
    "lag_10",
    "lag_15",
    "Rolling_Mean_3",
    "Rolling_Mean_5",
    "Rolling_Std_5",
    "Rolling_Mean_15",
    "Rolling_Std_15",
    "Rolling_Max_10",
    "Rolling_Min_10",
    "diff_1",
    "diff_3",
    "acceleration",
    "growth_rate_1",
    "growth_rate_5",
    "avg_duration_ms",
    "duration_lag_1",
    "duration_rolling_mean_5",
    "current_littles_concurrency",
    "sin_time",
    "cos_time",
]


def parse_window_seconds(window_size: str = "1min") -> float:
    """
    Convert a pandas frequency / offset string (e.g., '1min', '5min', '30s') into seconds.
    """
    try:
        td = pd.to_timedelta(window_size)
        seconds = float(td.total_seconds())
    except Exception as exc:
        raise ValueError(f"Invalid window_size '{window_size}': {exc}") from exc

    if seconds <= 0 or not np.isfinite(seconds):
        raise ValueError(f"window_size must correspond to a positive duration, got {seconds}s.")
    return seconds


def aggregate_time_windows(
    df: pd.DataFrame,
    window_size: str = "1min",
) -> pd.DataFrame:
    """
    Aggregate validated telemetry into uniform configurable time windows.

    Parameters
    ----------
    df : pd.DataFrame
        Validated telemetry DataFrame containing 'timestamp', 'invocations', 'avg_duration_ms'.
    window_size : str, default="1min"
        Pandas resample frequency string (e.g., '1min', '5min').

    Returns
    -------
    pd.DataFrame
        Time-window aggregated DataFrame sorted chronologically with uniform index.
    """
    validated = load_and_validate_workload(df)
    _ = parse_window_seconds(window_size)

    work = validated.copy()
    work["weighted_duration"] = work["invocations"] * work["avg_duration_ms"]
    work = work.set_index("timestamp").sort_index()

    resampled_inv = work["invocations"].resample(window_size).sum()
    resampled_w_dur = work["weighted_duration"].resample(window_size).sum()
    resampled_mean_dur = work["avg_duration_ms"].resample(window_size).mean()

    # Use invocation-weighted duration where invocations > 0, else mean duration, else forward-fill
    avg_dur = np.where(
        resampled_inv > 0,
        resampled_w_dur / np.maximum(resampled_inv, 1.0),
        resampled_mean_dur,
    )
    avg_dur_series = (
        pd.Series(avg_dur, index=resampled_inv.index)
        .ffill()
        .bfill()
        .fillna(float(validated["avg_duration_ms"].mean()))
    )

    out = pd.DataFrame(
        {
            "timestamp": resampled_inv.index,
            "invocations": resampled_inv.to_numpy(dtype=float),
            "avg_duration_ms": np.round(avg_dur_series.to_numpy(dtype=float), 2),
        }
    )

    if "p95_duration_ms" in work.columns:
        p95_series = (
            work["p95_duration_ms"]
            .resample(window_size)
            .max()
            .ffill()
            .bfill()
            .fillna(out["avg_duration_ms"] * 1.6)
        )
        out["p95_duration_ms"] = np.round(p95_series.to_numpy(dtype=float), 2)
    else:
        out["p95_duration_ms"] = np.round(out["avg_duration_ms"] * 1.6, 2)

    if "errors" in work.columns:
        out["errors"] = work["errors"].resample(window_size).sum().fillna(0).to_numpy(dtype=int)
    else:
        out["errors"] = 0

    if "regime" in work.columns:
        regime_series = (
            work["regime"]
            .resample(window_size)
            .agg(lambda s: s.mode().iloc[0] if len(s.mode()) > 0 else "regular")
        )
        out["regime"] = regime_series.to_numpy(dtype=object)
    else:
        out["regime"] = "custom"

    return out.reset_index(drop=True)


def engineer_features(
    df: pd.DataFrame,
    horizon_steps: int = 1,
    window_size: str = "1min",
    drop_na_target: bool = True,
    drop_na_features: bool = True,
) -> pd.DataFrame:
    """
    Engineer strictly causal features at time t and optionally attach future demand target at t + h.

    Guarantees zero data leakage:
    - All features at row t are computed exclusively from indices <= t.
    - Target 'target_invocations' at row t is strictly `invocations[t + horizon_steps]`.

    Parameters
    ----------
    df : pd.DataFrame
        Time-window aggregated workload DataFrame.
    horizon_steps : int, default=1
        Number of future time windows ahead to predict (must be >= 1).
    window_size : str, default="1min"
        Window size string used to compute Little's Law instantaneous concurrency.
    drop_na_target : bool, default=True
        Whether to drop the trailing `horizon_steps` rows where future target is unknown.
    drop_na_features : bool, default=True
        Whether to drop initial warm-up rows where maximum lag (15 steps) is unavailable.

    Returns
    -------
    pd.DataFrame
        DataFrame containing original columns, engineered `FEATURE_COLUMNS`, and `target_invocations`.
    """
    if horizon_steps < 1:
        raise ValueError(f"horizon_steps must be >= 1 to prevent look-ahead leakage, got {horizon_steps}.")

    window_seconds = parse_window_seconds(window_size)
    feat = df.copy().sort_values("timestamp").reset_index(drop=True)
    feat["timestamp"] = pd.to_datetime(feat["timestamp"])

    inv = feat["invocations"].astype(float)
    dur = feat["avg_duration_ms"].astype(float)

    # 1. Lagged invocation counts (strictly past windows: t-1, t-2, ..., t-15)
    feat["lag_1"] = inv.shift(1)
    feat["lag_2"] = inv.shift(2)
    feat["lag_3"] = inv.shift(3)
    feat["lag_5"] = inv.shift(5)
    feat["lag_10"] = inv.shift(10)
    feat["lag_15"] = inv.shift(15)

    # 2. Causal rolling statistics up to and including window t
    feat["Rolling_Mean_3"] = inv.rolling(window=3, min_periods=3).mean()
    feat["Rolling_Mean_5"] = inv.rolling(window=5, min_periods=5).mean()
    feat["Rolling_Std_5"] = inv.rolling(window=5, min_periods=5).std(ddof=0).fillna(0.0)
    feat["Rolling_Mean_15"] = inv.rolling(window=15, min_periods=15).mean()
    feat["Rolling_Std_15"] = inv.rolling(window=15, min_periods=15).std(ddof=0).fillna(0.0)
    feat["Rolling_Max_10"] = inv.rolling(window=10, min_periods=10).max()
    feat["Rolling_Min_10"] = inv.rolling(window=10, min_periods=10).min()

    # 3. First differences, acceleration, and bounded relative growth rates
    feat["diff_1"] = inv - feat["lag_1"]
    feat["diff_3"] = inv - feat["lag_3"]
    prev_diff_1 = feat["lag_1"] - feat["lag_2"]
    feat["acceleration"] = feat["diff_1"] - prev_diff_1

    feat["growth_rate_1"] = np.clip(
        (inv - feat["lag_1"]) / np.maximum(feat["lag_1"], 1.0),
        -5.0,
        10.0,
    )
    feat["growth_rate_5"] = np.clip(
        (inv - feat["lag_5"]) / np.maximum(feat["lag_5"], 1.0),
        -5.0,
        10.0,
    )

    # 4. Execution duration features & Little's Law instantaneous concurrency at time t
    feat["duration_lag_1"] = dur.shift(1)
    feat["duration_rolling_mean_5"] = dur.rolling(window=5, min_periods=5).mean()
    feat["current_littles_concurrency"] = (inv / window_seconds) * (dur / 1000.0)

    # 5. Cyclical time-of-day features
    minute_of_day = feat["timestamp"].dt.hour * 60.0 + feat["timestamp"].dt.minute
    feat["sin_time"] = np.sin(2.0 * np.pi * minute_of_day / 1440.0)
    feat["cos_time"] = np.cos(2.0 * np.pi * minute_of_day / 1440.0)

    # 6. Future target strictly at t + horizon_steps
    feat["target_invocations"] = inv.shift(-horizon_steps)
    feat["target_timestamp"] = feat["timestamp"].shift(-horizon_steps)

    if drop_na_features:
        feat = feat.dropna(subset=FEATURE_COLUMNS)

    if drop_na_target:
        feat = feat.dropna(subset=["target_invocations"])

    return feat.reset_index(drop=True)


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split a chronologically ordered dataset into contiguous Train, Validation, and Test sets.

    Never shuffles observations, preserving temporal ordering and preventing look-ahead bias.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered DataFrame sorted by timestamp.
    train_ratio : float, default=0.70
        Proportion of earliest rows allocated to training.
    val_ratio : float, default=0.15
        Proportion of middle rows allocated to validation.
    test_ratio : float, default=0.15
        Proportion of latest rows allocated to testing.

    Returns
    -------
    tuple of (train_df, val_df, test_df)
    """
    if any(r <= 0 for r in (train_ratio, val_ratio, test_ratio)):
        raise ValueError("train_ratio, val_ratio, and test_ratio must all be strictly positive.")
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-3):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio:.4f}."
        )

    n = len(df)
    if n < 15:
        raise ValueError(
            f"Insufficient rows ({n}) for chronological train/val/test split. Need at least 15 rows."
        )

    sorted_df = df.sort_values("timestamp").reset_index(drop=True)
    train_end = max(1, int(round(n * train_ratio)))
    val_end = max(train_end + 1, int(round(n * (train_ratio + val_ratio))))
    if val_end >= n:
        val_end = n - 1
        train_end = max(1, min(train_end, val_end - 1))

    train_df = sorted_df.iloc[:train_end].copy().reset_index(drop=True)
    val_df = sorted_df.iloc[train_end:val_end].copy().reset_index(drop=True)
    test_df = sorted_df.iloc[val_end:].copy().reset_index(drop=True)

    return train_df, val_df, test_df


def prepare_pipeline_splits(
    source: Union[str, pd.DataFrame],
    window_size: str = "1min",
    horizon_steps: int = 1,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Dict[str, pd.DataFrame]:
    """
    End-to-end preprocessing helper: load & validate -> aggregate windows -> engineer features -> split.
    """
    raw_df = load_and_validate_workload(source)
    agg_df = aggregate_time_windows(raw_df, window_size=window_size)
    feat_df = engineer_features(
        agg_df,
        horizon_steps=horizon_steps,
        window_size=window_size,
        drop_na_target=True,
        drop_na_features=True,
    )
    train_df, val_df, test_df = chronological_split(
        feat_df,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )
    return {
        "raw": raw_df,
        "aggregated": agg_df,
        "features": feat_df,
        "train": train_df,
        "val": val_df,
        "test": test_df,
    }
