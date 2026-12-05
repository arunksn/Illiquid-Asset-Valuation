"""Input-shift sensitivity diagnostics; these are not counterfactual market labels."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _summarize(name, frame, model, calibrator, reference_prediction, reference_lower, reference_upper):
    prediction, scale = model.predict(frame)
    lower, upper = calibrator.predict_interval(prediction, scale)
    delta = prediction - reference_prediction
    width = upper - lower
    ref_width = reference_upper - reference_lower
    return {
        "scenario": name,
        "rows": int(len(frame)),
        "finite_predictions": bool(np.isfinite(prediction).all()),
        "finite_intervals": bool(np.isfinite(lower).all() and np.isfinite(upper).all()),
        "ordered_intervals": bool(np.all(lower <= upper)),
        "median_prediction_change": float(np.median(delta)),
        "p05_prediction_change": float(np.quantile(delta, .05)),
        "p95_prediction_change": float(np.quantile(delta, .95)),
        "median_absolute_prediction_change": float(np.median(np.abs(delta))),
        "median_interval_width": float(np.median(width)),
        "median_interval_width_change": float(np.median(width - ref_width)),
        "interpretation": "input sensitivity only; observed labels are unchanged and are not stressed-market ground truth"
    }


def run_stress_suite(test: pd.DataFrame, model, calibrator) -> dict:
    """Evaluate transparent input perturbations against the same test rows."""
    base_prediction, base_scale = model.predict(test)
    base_lower, base_upper = calibrator.predict_interval(base_prediction, base_scale)
    scenarios = []

    # Explicit scenario magnitudes are assumptions for sensitivity analysis, not
    # learned coefficients or valuation rules. Domain floors preserve valid inputs.
    shocks = {
        "credit_spread_plus_100bp": lambda x: x.__setitem__("credit_spread", x["credit_spread"] + .01),
        "credit_spread_plus_300bp": lambda x: x.__setitem__("credit_spread", x["credit_spread"] + .03),
        "benchmark_yield_plus_100bp": lambda x: x.__setitem__("benchmark_yield", x["benchmark_yield"] + .01),
        "benchmark_yield_minus_100bp": lambda x: x.__setitem__("benchmark_yield", x["benchmark_yield"] - .01),
        "stale_trade_plus_30_days": lambda x: x.__setitem__("days_since_last_trade", x["days_since_last_trade"] + 30.0),
        "liquidity_deterioration": lambda x: (
            x.__setitem__("days_since_last_trade", x["days_since_last_trade"] * 2.0 + 7.0),
            x.__setitem__("trades_30d", x["trades_30d"] * .5),
            x.__setitem__("avg_volume_30d", x["avg_volume_30d"] * .5),
            x.__setitem__("bid_ask_spread_bps", x["bid_ask_spread_bps"] * 1.5 + 5.0)
        )
    }
    for name, transform in shocks.items():
        shifted = test.copy(deep=True)
        transform(shifted)
        # The benchmark shock stays within the documented input support.
        if name.startswith("benchmark_yield"):
            shifted["benchmark_yield"] = shifted["benchmark_yield"].clip(-.2, 1.0)
        scenarios.append(_summarize(name, shifted, model, calibrator,
                                    base_prediction, base_lower, base_upper))

    return {
        "method": "paired deterministic feature perturbations on chronological test rows",
        "baseline_rows": int(len(test)),
        "baseline_median_interval_width": float(np.median(base_upper - base_lower)),
        "scenario_assumptions": {
            "credit_spread": "additive +100bp and +300bp",
            "benchmark_yield": "additive +/-100bp",
            "staleness": "+30 calendar days",
            "liquidity": "days stale x2 +7; trades and volume x0.5; bid-ask spread x1.5 +5bp"
        },
        "scenarios": scenarios,
        "warning": "No target labels are altered. Results measure model response to shifted inputs only; they do not establish stressed-market pricing accuracy or coverage."
    }


def calibration_drift_diagnostic(y, lower, upper) -> dict:
    """Compare equal chronological halves; descriptive only, no significance claim."""
    y = np.asarray(y, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    n = len(y)
    if n < 4:
        return {"status": "insufficient_rows"}
    mid = n // 2
    groups = {"first_half": (y[:mid], lower[:mid], upper[:mid]),
              "second_half": (y[mid:], lower[mid:], upper[mid:])}
    result = {}
    for name, (actual, lo, hi) in groups.items():
        result[name] = {
            "rows": int(len(actual)),
            "coverage": float(np.mean((actual >= lo) & (actual <= hi))),
            "mean_width": float(np.mean(hi - lo)),
            "mean_absolute_error_to_interval": float(np.mean(np.maximum.reduce([lo-actual, actual-hi, np.zeros(len(actual))])))
        }
    result["coverage_change_second_minus_first"] = result["second_half"]["coverage"] - result["first_half"]["coverage"]
    result["warning"] = "Chronological descriptive diagnostic on the selected dataset; not proof of causal regime drift."
    return result
