import pytest
from src.pricing.dcf import dcf_price

def test_dcf_positive_price():
    assert dcf_price(.08, 3, 100, .05, .01) > 0

def test_dcf_rejects_invalid_maturity():
    with pytest.raises(ValueError):
        dcf_price(.08, 0, 100, .05, .01)

def test_dcf_supports_maturity_beyond_twelve_years():
    assert 0 < dcf_price(.07, 20.5, 100, .04, .02) < 200

def test_fractional_maturity_scales_final_coupon():
    assert dcf_price(.08, .5, 100, 0, 0) == pytest.approx(104.0)

def test_higher_discount_rate_reduces_price():
    low = dcf_price(.08, 5, 100, .03, .01)
    high = dcf_price(.08, 5, 100, .06, .01)
    assert high < low

def test_higher_coupon_increases_price():
    low = dcf_price(.04, 5, 100, .05, .01)
    high = dcf_price(.08, 5, 100, .05, .01)
    assert high > low
