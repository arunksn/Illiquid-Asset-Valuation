import numpy as np
import pytest
from src.uncertainty.conformal import NormalizedSplitConformal

def test_conformal_interval_order_and_contains_point():
    c = NormalizedSplitConformal(.1).fit([10, 11, 9, 12, 10], [10, 10, 10, 10, 10], [1]*5)
    lo, hi = c.predict_interval([10], [1])
    assert lo[0] <= 10 <= hi[0]

def test_requires_fit():
    with pytest.raises(RuntimeError):
        NormalizedSplitConformal().predict_interval([1], [1])
