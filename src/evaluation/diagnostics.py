import numpy as np
import pandas as pd

def coverage_by_liquidity(frame, y_true, lower, upper):
    """Descriptive subgroup diagnostics; never used as a lookup-based predictor."""
    days = frame["days_since_last_trade"].to_numpy(dtype=float)
    truth = np.asarray(y_true, dtype=float)
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    # Buckets are descriptive reporting bands, not valuation rules.
    groups = pd.cut(days, bins=[-np.inf, 7, 30, 90, np.inf],
                    labels=["0-7d", "8-30d", "31-90d", "90d+"])
    result = {}
    for group in groups.categories:
        mask = np.asarray(groups == group)
        if mask.sum() == 0:
            continue
        result[str(group)] = {
            "count": int(mask.sum()),
            "coverage": float(np.mean((truth[mask] >= lo[mask]) & (truth[mask] <= hi[mask]))),
            "mean_width": float(np.mean(hi[mask] - lo[mask]))
        }
    return result
