"""
Workload Telemetry Generator and Validator (Feature 1).

Generates reproducible synthetic serverless invocation telemetry with explicit traffic regimes:
- Quiet periods
- Regular steady traffic
- Gradual increases and decreases (ramps)
- Sudden traffic bursts (flash crowds / spikes)
- Periodic diurnal/cyclical patterns
- Configurable execution durations with realistic variance

Also provides strict schema and data validation for user-provided CSV files.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd


class WorkloadValidationError(ValueError):
    """Raised when workload telemetry fails schema, value, duplicate, or ordering validation."""


REQUIRED_COLUMNS = ("timestamp", "invocations", "avg_duration_ms")
OPTIONAL_COLUMNS = ("p95_duration_ms", "errors", "regime")


def generate_synthetic_workload(
    n_minutes: int = 2880,
    start_time: str = "2026-03-01 00:00:00",
    freq: str = "1min",
    base_duration_ms: float = 420.0,
    seed: int = 42,
    output_path: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """
    Generate reproducible synthetic serverless workload telemetry at minute resolution.

    The generated workload cycles through realistic serverless traffic regimes:
    - 'quiet': Very low background traffic (0 - 8 invocations/min)
    - 'regular': Moderate steady traffic with Poisson noise
    - 'periodic': Smooth sinusoidal diurnal-like wave
    - 'gradual_ramp': Sustained linear/smooth ramp-up followed by ramp-down
    - 'burst': Sudden sharp multi-minute spike with rapid onset and decay

    Parameters
    ----------
    n_minutes : int, default=2880
        Number of time windows to generate (2880 minutes = 48 hours).
    start_time : str, default="2026-03-01 00:00:00"
        ISO timestamp for the first observation.
    freq : str, default="1min"
        Pandas frequency string for window spacing.
    base_duration_ms : float, default=240.0
        Configurable average execution duration in milliseconds during normal load.
    seed : int, default=42
        Random seed for reproducibility.
    output_path : str or Path, optional
        If provided, writes the generated DataFrame to CSV at this path.

    Returns
    -------
    pd.DataFrame
        Validated DataFrame with columns:
        ['timestamp', 'invocations', 'avg_duration_ms', 'p95_duration_ms', 'errors', 'regime']
    """
    if n_minutes < 10:
        raise ValueError("n_minutes must be at least 10 to generate meaningful workload patterns.")
    if base_duration_ms <= 0 or not np.isfinite(base_duration_ms):
        raise ValueError("base_duration_ms must be a finite positive number.")

    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start=start_time, periods=n_minutes, freq=freq)
    t = np.arange(n_minutes, dtype=float)

    # Underlying periodic component: 24-hour cycle (1440 mins) + 4-hour harmonic (240 mins)
    diurnal = 90.0 * (1.0 + np.sin(2.0 * np.pi * (t - 360.0) / 1440.0))
    harmonic = 35.0 * (1.0 + np.sin(2.0 * np.pi * t / 240.0))

    invocations = np.zeros(n_minutes, dtype=float)
    regimes = np.empty(n_minutes, dtype=object)

    # Assign structured regimes in blocks so every split (train, val, test) contains all regimes
    # Cycle length of 360 minutes (6 hours) repeated across the dataset
    cycle_len = 360
    for idx in range(n_minutes):
        pos = idx % cycle_len
        cycle_idx = idx // cycle_len

        if pos < 50:
            # Quiet period
            regimes[idx] = "quiet"
            rate = 6.0 + 4.0 * np.sin(2.0 * np.pi * pos / 50.0)
            invocations[idx] = rng.poisson(max(0.5, rate))
        elif pos < 130:
            # Regular steady traffic modulated slightly by diurnal cycle
            regimes[idx] = "regular"
            rate = 140.0 + 0.45 * diurnal[idx] + rng.normal(0.0, 8.0)
            invocations[idx] = rng.poisson(max(10.0, rate))
        elif pos < 220:
            # Gradual increase and decrease (90 minutes total: 45 min up, 45 min down)
            regimes[idx] = "gradual_ramp"
            ramp_pos = pos - 130
            if ramp_pos < 45:
                ramp_factor = ramp_pos / 45.0
            else:
                ramp_factor = (90.0 - ramp_pos) / 45.0
            rate = 120.0 + 480.0 * ramp_factor + 0.35 * diurnal[idx]
            invocations[idx] = rng.poisson(max(10.0, rate))
        elif pos < 310:
            # Periodic wave pattern
            regimes[idx] = "periodic"
            wave_pos = pos - 220
            wave = 175.0 * (1.0 + np.sin(2.0 * np.pi * wave_pos / 30.0))
            rate = 100.0 + wave + 0.4 * harmonic[idx]
            invocations[idx] = rng.poisson(max(10.0, rate))
        else:
            # Sudden burst regime inside the final 50-minute block of each cycle
            local_pos = pos - 310
            # Two multi-minute bursts with rapid build-up and decay so short-horizon models can detect onset
            burst_1 = 680.0 * np.exp(-0.5 * ((local_pos - 15.0) / 3.5) ** 2)
            burst_2 = (560.0 + 70.0 * (cycle_idx % 3)) * np.exp(-0.5 * ((local_pos - 36.0) / 3.0) ** 2)
            burst_val = burst_1 + burst_2
            if burst_val > 50.0:
                regimes[idx] = "burst"
            else:
                regimes[idx] = "regular"
            rate = 130.0 + 0.35 * diurnal[idx] + burst_val
            invocations[idx] = rng.poisson(max(10.0, rate))

    invocations_int = np.maximum(0, np.round(invocations)).astype(int)

    # Execution duration increases mildly under heavy load due to downstream contention, plus log-normal noise
    load_ratio = invocations_int / max(1.0, float(np.percentile(invocations_int, 90)))
    noise_factor = rng.lognormal(mean=0.0, sigma=0.07, size=n_minutes)
    avg_duration_ms = np.round(
        base_duration_ms * (1.0 + 0.18 * np.clip(load_ratio, 0.0, 2.5)) * noise_factor,
        2,
    )
    avg_duration_ms = np.clip(avg_duration_ms, 10.0, base_duration_ms * 5.0)

    # P95 duration is ~1.45x to 1.85x of average duration
    p95_multiplier = rng.uniform(1.45, 1.85, size=n_minutes)
    p95_duration_ms = np.round(avg_duration_ms * p95_multiplier, 2)

    # Small synthetic error count during heavy bursts
    error_prob = np.where(regimes == "burst", 0.012, 0.0015)
    errors = rng.binomial(n=invocations_int, p=error_prob)

    df = pd.DataFrame(
        {
            "timestamp": timestamps.strftime("%Y-%m-%d %H:%M:%S"),
            "invocations": invocations_int,
            "avg_duration_ms": avg_duration_ms,
            "p95_duration_ms": p95_duration_ms,
            "errors": errors,
            "regime": regimes,
        }
    )

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_file, index=False)

    # Validate before returning to guarantee compliance
    return load_and_validate_workload(df)


def load_and_validate_workload(
    source: Union[str, Path, pd.DataFrame],
    require_sorted: bool = True,
) -> pd.DataFrame:
    """
    Load workload telemetry from a CSV file path or DataFrame and strictly validate schema & values.

    Validation rules:
    1. Input must not be empty.
    2. Required columns ('timestamp', 'invocations', 'avg_duration_ms') must exist.
       (If 'duration_ms' is provided instead of 'avg_duration_ms', it is mapped cleanly.)
    3. No missing/null timestamps or unparseable timestamps.
    4. No duplicate timestamps (duplicate records are strictly rejected).
    5. Timestamps must be in strictly increasing chronological order when `require_sorted=True`.
    6. 'invocations' must be finite, non-null, and non-negative (>= 0).
    7. 'avg_duration_ms' must be finite, non-null, and strictly positive (> 0).

    Parameters
    ----------
    source : str, Path, or pd.DataFrame
        Path to CSV file or an in-memory DataFrame.
    require_sorted : bool, default=True
        If True, raises WorkloadValidationError if timestamps are not strictly increasing.

    Returns
    -------
    pd.DataFrame
        Validated copy of the DataFrame with parsed `pd.Timestamp` in `timestamp`.

    Raises
    ------
    WorkloadValidationError
        If any schema, value, duplicate, or ordering check fails.
    """
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise WorkloadValidationError(f"Workload file does not exist: {path}")
        try:
            df = pd.read_csv(path)
        except Exception as exc:
            raise WorkloadValidationError(f"Failed to read CSV file '{path}': {exc}") from exc
    elif isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        raise WorkloadValidationError(
            f"Unsupported workload source type: {type(source).__name__}. Expected path or DataFrame."
        )

    if df.empty:
        raise WorkloadValidationError("Workload dataset is empty (0 rows).")

    # Support alias 'duration_ms' if user provides event/window telemetry with that column name
    if "avg_duration_ms" not in df.columns and "duration_ms" in df.columns:
        df = df.rename(columns={"duration_ms": "avg_duration_ms"})

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise WorkloadValidationError(
            f"Missing required column(s): {missing_cols}. Required schema: {list(REQUIRED_COLUMNS)}"
        )

    # 1. Validate timestamps
    if df["timestamp"].isna().any():
        na_count = int(df["timestamp"].isna().sum())
        raise WorkloadValidationError(f"Found {na_count} missing (null/NaN) timestamp value(s).")

    # Reject empty strings in timestamp
    if df["timestamp"].astype(str).str.strip().eq("").any():
        raise WorkloadValidationError("Found blank/empty timestamp string(s).")

    try:
        parsed_ts = pd.to_datetime(df["timestamp"], errors="raise")
    except Exception as exc:
        raise WorkloadValidationError(f"Invalid timestamp format encountered: {exc}") from exc

    if parsed_ts.isna().any():
        raise WorkloadValidationError("Timestamp parsing produced NaT values.")

    df["timestamp"] = parsed_ts

    # 2. Check duplicate timestamps / duplicate records
    dup_mask = df["timestamp"].duplicated(keep=False)
    if dup_mask.any():
        dup_examples = df.loc[dup_mask, "timestamp"].head(3).astype(str).tolist()
        raise WorkloadValidationError(
            f"Duplicate timestamps detected ({int(dup_mask.sum())} rows affected). "
            f"Examples: {dup_examples}"
        )

    # 3. Check chronological ordering
    if require_sorted:
        if not df["timestamp"].is_monotonic_increasing:
            raise WorkloadValidationError(
                "Timestamps are not in strictly increasing chronological order."
            )
    else:
        df = df.sort_values("timestamp").reset_index(drop=True)

    # 4. Validate invocations
    if df["invocations"].isna().any():
        raise WorkloadValidationError("Column 'invocations' contains missing/NaN values.")

    try:
        inv_num = pd.to_numeric(df["invocations"], errors="raise").to_numpy(dtype=float)
    except Exception as exc:
        raise WorkloadValidationError(
            f"Column 'invocations' contains non-numeric values: {exc}"
        ) from exc

    if not np.all(np.isfinite(inv_num)):
        raise WorkloadValidationError("Column 'invocations' contains infinite or NaN values.")

    if np.any(inv_num < 0):
        raise WorkloadValidationError("Column 'invocations' contains negative values.")

    df["invocations"] = inv_num

    # 5. Validate avg_duration_ms
    if df["avg_duration_ms"].isna().any():
        raise WorkloadValidationError("Column 'avg_duration_ms' contains missing/NaN values.")

    try:
        dur_num = pd.to_numeric(df["avg_duration_ms"], errors="raise").to_numpy(dtype=float)
    except Exception as exc:
        raise WorkloadValidationError(
            f"Column 'avg_duration_ms' contains non-numeric values: {exc}"
        ) from exc

    if not np.all(np.isfinite(dur_num)):
        raise WorkloadValidationError("Column 'avg_duration_ms' contains infinite or NaN values.")

    if np.any(dur_num <= 0):
        raise WorkloadValidationError(
            "Column 'avg_duration_ms' must contain strictly positive (> 0) execution durations."
        )

    df["avg_duration_ms"] = dur_num

    # Fill optional defaults if absent
    if "p95_duration_ms" not in df.columns:
        df["p95_duration_ms"] = np.round(df["avg_duration_ms"] * 1.6, 2)
    else:
        p95_num = pd.to_numeric(df["p95_duration_ms"], errors="coerce")
        if p95_num.isna().any() or np.any(p95_num <= 0):
            raise WorkloadValidationError("Column 'p95_duration_ms' contains invalid or non-positive values.")
        df["p95_duration_ms"] = p95_num.astype(float)

    if "errors" not in df.columns:
        df["errors"] = 0
    else:
        err_num = pd.to_numeric(df["errors"], errors="coerce")
        if err_num.isna().any() or np.any(err_num < 0):
            raise WorkloadValidationError("Column 'errors' contains invalid or negative values.")
        df["errors"] = err_num.astype(int)

    if "regime" not in df.columns:
        df["regime"] = "custom"

    return df.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic serverless workload telemetry CSV."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/workload.csv",
        help="Output CSV path (default: data/workload.csv)",
    )
    parser.add_argument(
        "--minutes",
        type=int,
        default=2880,
        help="Number of 1-minute observations to generate (default: 2880 = 48h)",
    )
    parser.add_argument(
        "--base-duration-ms",
        type=float,
        default=420.0,
        help="Baseline average execution duration in ms (default: 420.0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    args = parser.parse_args()

    df = generate_synthetic_workload(
        n_minutes=args.minutes,
        base_duration_ms=args.base_duration_ms,
        seed=args.seed,
        output_path=args.output,
    )
    regime_counts = df["regime"].value_counts().to_dict()
    print(
        f"Generated {len(df)} telemetry windows -> {args.output} | "
        f"Invocations min={df['invocations'].min():.0f}, mean={df['invocations'].mean():.1f}, "
        f"max={df['invocations'].max():.0f} | Regimes={regime_counts}"
    )


if __name__ == "__main__":
    main()
