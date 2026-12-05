import numpy as np

def regression_metrics(y_true, y_pred):
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    err = y-p
    return {"mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err**2))),
            "mape_pct": float(np.mean(np.abs(err)/np.maximum(np.abs(y), 1e-8))*100)}

def interval_metrics(y_true, lower, upper, target_coverage=0.90):
    y = np.asarray(y_true, dtype=float)
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if np.any(lo > hi):
        raise ValueError("Lower interval bound exceeds upper bound")
    covered = (y >= lo) & (y <= hi)
    alpha = 1-target_coverage
    width = hi-lo
    # Winkler interval score for a central (1-alpha) interval.
    score = width.copy()
    score += (2/alpha)*(lo-y)*(y < lo)
    score += (2/alpha)*(y-hi)*(y > hi)
    return {"empirical_coverage": float(np.mean(covered)),
            "mean_interval_width": float(np.mean(width)),
            "winkler_score": float(np.mean(score)),
            "target_coverage": float(target_coverage)}
