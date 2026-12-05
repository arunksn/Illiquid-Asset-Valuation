"""Evaluation uncertainty and split-integrity diagnostics.

Block-bootstrap intervals describe uncertainty in aggregate holdout metrics; they
are not prediction intervals for individual bonds and do not repair non-stationarity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def temporal_split_audit(train: pd.DataFrame, calibration: pd.DataFrame,
                         test: pd.DataFrame) -> dict:
    parts = {"train": train, "calibration": calibration, "test": test}
    dates = {}
    for name, frame in parts.items():
        if frame.empty:
            raise ValueError(f"{name} partition must not be empty")
        if "observation_date" not in frame:
            raise ValueError("Every partition must contain observation_date")
        dt = pd.to_datetime(frame["observation_date"], errors="coerce")
        if dt.isna().any():
            raise ValueError(f"{name} contains invalid observation_date values")
        dates[name] = (dt.min(), dt.max())
        if not dt.is_monotonic_increasing:
            raise ValueError(f"{name} partition is not chronologically ordered")
    if not (dates["train"][1] < dates["calibration"][0]
            and dates["calibration"][1] < dates["test"][0]):
        raise ValueError("Train, calibration and test date ranges must be strictly disjoint and ordered")
    return {
        "passed": True,
        "method": "strict chronological date-boundary audit",
        "partitions": {
            name: {"rows": int(len(frame)), "start": dates[name][0].isoformat(),
                   "end": dates[name][1].isoformat()}
            for name, frame in parts.items()
        },
        "boundary_gaps_days": {
            "train_to_calibration": int((dates["calibration"][0] - dates["train"][1]).days),
            "calibration_to_test": int((dates["test"][0] - dates["calibration"][1]).days)
        }
    }


def _block_indices(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    """Circular moving-block bootstrap indices, preserving local order."""
    blocks = []
    while sum(len(x) for x in blocks) < n:
        start = int(rng.integers(0, n))
        blocks.append((start + np.arange(block_length)) % n)
    return np.concatenate(blocks)[:n]


def block_bootstrap_metric_intervals(y_true, y_pred, lower, upper,
                                     target_coverage: float = .90,
                                     replicates: int = 500, seed: int = 2026,
                                     block_length: int | None = None) -> dict:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if not (len(y) == len(p) == len(lo) == len(hi)) or len(y) < 10:
        raise ValueError("Metric arrays must have equal length and at least 10 observations")
    if not all(np.isfinite(a).all() for a in (y, p, lo, hi)):
        raise ValueError("Metric arrays must be finite")
    if np.any(lo > hi):
        raise ValueError("Interval lower bounds must not exceed upper bounds")
    if not 0 < target_coverage < 1 or replicates < 100:
        raise ValueError("target_coverage must be in (0,1) and replicates must be >=100")
    n = len(y)
    block = int(block_length or max(2, round(np.sqrt(n))))
    if block < 1 or block > n:
        raise ValueError("block_length must be between 1 and sample size")
    rng = np.random.default_rng(seed)
    samples = {k: np.empty(replicates, dtype=float)
               for k in ("mae", "rmse", "coverage", "mean_interval_width")}
    for b in range(replicates):
        idx = _block_indices(n, block, rng)
        err = y[idx] - p[idx]
        samples["mae"][b] = np.mean(np.abs(err))
        samples["rmse"][b] = np.sqrt(np.mean(err ** 2))
        samples["coverage"][b] = np.mean((y[idx] >= lo[idx]) & (y[idx] <= hi[idx]))
        samples["mean_interval_width"][b] = np.mean(hi[idx] - lo[idx])
    return {
        "method": "circular moving-block bootstrap percentile interval",
        "confidence_level": .95,
        "replicates": int(replicates),
        "block_length": block,
        "seed": int(seed),
        "metrics": {name: {
            "estimate": float(np.mean({
                "mae": np.abs(y-p), "rmse": (y-p)**2,
                "coverage": ((y >= lo) & (y <= hi)).astype(float),
                "mean_interval_width": hi-lo
            }[name]) if name != "rmse" else np.sqrt(np.mean((y-p)**2))),
            "ci_95": [float(np.quantile(values, .025)), float(np.quantile(values, .975))]
        } for name, values in samples.items()},
        "warning": "Descriptive metric uncertainty under a moving-block resampling assumption; not a guarantee under structural breaks or non-stationarity."
    }
