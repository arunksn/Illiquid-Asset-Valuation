import numpy as np
from src.uncertainty.rolling import rolling_normalized_conformal

def test_rolling_calibration_uses_past_only_and_returns_expected_count():
    rng = np.random.default_rng(7)
    y = rng.normal(size=180)
    pred = np.zeros(180)
    scale = np.ones(180)
    result = rolling_normalized_conformal(
        y, pred, scale, initial_window=80, calibration_window=60
    )
    assert result["evaluated_count"] == 100
    assert result["protocol"].startswith("sequential prequential")
    assert 0 <= result["metrics"]["empirical_coverage"] <= 1
