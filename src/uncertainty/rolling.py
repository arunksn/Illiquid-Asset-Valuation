"""Prequential rolling calibration diagnostics with past-only calibration windows."""
import numpy as np
from src.uncertainty.conformal import NormalizedSplitConformal
from src.evaluation.metrics import interval_metrics

def rolling_normalized_conformal(y_true, y_pred, scale, initial_window=100,
                                 calibration_window=250, alpha=.10):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    s = np.maximum(np.asarray(scale, dtype=float), 1e-8)
    if not (len(y) == len(p) == len(s)):
        raise ValueError("Rolling arrays must have equal lengths")
    if initial_window < 1 or calibration_window < 1 or len(y) <= initial_window:
        raise ValueError("Insufficient observations for rolling calibration")
    lower = np.empty(len(y)-initial_window)
    upper = np.empty(len(y)-initial_window)
    actual = y[initial_window:]
    for j, idx in enumerate(range(initial_window, len(y))):
        start = max(0, idx-calibration_window)
        cal = NormalizedSplitConformal(alpha).fit(y[start:idx], p[start:idx], s[start:idx])
        lo, hi = cal.predict_interval(p[idx:idx+1], s[idx:idx+1])
        lower[j], upper[j] = lo[0], hi[0]
    return {
        "metrics": interval_metrics(actual, lower, upper, 1-alpha),
        "evaluated_count": int(len(actual)),
        "initial_window": int(initial_window),
        "calibration_window": int(calibration_window),
        "protocol": "sequential prequential; each prediction calibrated only on earlier observed outcomes"
    }
