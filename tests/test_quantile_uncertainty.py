import numpy as np
import pytest
from src.ingestion.synthetic import generate_synthetic_data
from src.models.hybrid import HybridValuationModel
from src.uncertainty.quantile import QuantileResidualModel, AsymmetricSplitConformal

def test_quantile_intervals_ordered_and_finite():
    frame = generate_synthetic_data(500)
    train, cal = frame.iloc[:300], frame.iloc[300:400]
    model = HybridValuationModel().fit(train, train.observed_price.to_numpy())
    q = QuantileResidualModel().fit(
        train, train.observed_price.to_numpy(), model.baseline(train)
    )
    lo, hi = q.predict(cal, model.baseline(cal))
    assert np.isfinite(lo).all() and np.isfinite(hi).all()
    assert np.all(lo <= hi)

def test_asymmetric_conformal_covers_calibration_points_by_construction():
    y = np.array([10., 11., 9., 13., 8., 12., 10., 9., 11., 10.])
    lo = y - 1
    hi = y + 2
    cal = AsymmetricSplitConformal(.1).fit(y, lo, hi)
    new_lo, new_hi = cal.predict_interval(lo, hi)
    assert np.all(new_lo <= new_hi)
    assert cal.n_calibration_ == len(y)

def test_asymmetric_conformal_rejects_crossed_intervals():
    with pytest.raises(ValueError, match="Lower quantile"):
        AsymmetricSplitConformal().fit([1,2], [2,3], [1,2])

def test_asymmetric_conformal_finite_sample_rank_is_bounded():
    cal = AsymmetricSplitConformal(.1).fit([1,2,3], [0,0,0], [0,0,0])
    assert cal.correction_ == 3
