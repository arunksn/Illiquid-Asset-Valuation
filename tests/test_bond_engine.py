from datetime import date
import pytest
from src.pricing.bond import (
    BondTerms, accrued_interest, price_bond, price_and_risk,
    yield_to_maturity, year_fraction, adjust_business_day
)

def terms(settlement="2025-01-15", day_count="ACT/365F", frequency=2):
    return BondTerms.from_values(
        "2020-01-15", "2030-01-15", settlement, 0.06, 100.0,
        frequency, day_count, "UNADJUSTED"
    )

@pytest.mark.parametrize("convention,expected", [
    ("ACT/365F", 1/365), ("ACT/360", 1/360), ("30/360", 1/360)
])
def test_day_count_one_day(convention, expected):
    assert year_fraction(date(2025,1,1), date(2025,1,2), convention) == pytest.approx(expected)

def test_accrued_interest_between_semiannual_coupon_dates():
    t = terms("2025-04-15")
    assert accrued_interest(t) == pytest.approx(100.0 * .06 * 90 / 365, abs=1e-10)

def test_clean_plus_accrued_equals_dirty():
    result = price_bond(terms("2025-04-15"), .05)
    assert result["clean_price"] + result["accrued_interest"] == pytest.approx(result["dirty_price"])

def test_yield_to_maturity_round_trip():
    t = terms("2025-04-15")
    original_yield = .0475
    clean = price_bond(t, original_yield)["clean_price"]
    recovered = yield_to_maturity(t, clean)
    assert recovered == pytest.approx(original_yield, abs=1e-9)

def test_duration_positive_and_dv01_positive_for_positive_yield():
    risk = price_and_risk(terms(), .05)
    assert risk["modified_duration"] > 0
    assert risk["macaulay_duration"] > 0
    assert risk["convexity"] > 0
    assert risk["dv01"] > 0

def test_higher_yield_reduces_bond_price():
    t = terms()
    assert price_bond(t, .06)["dirty_price"] < price_bond(t, .04)["dirty_price"]

def test_following_and_preceding_weekend_adjustments():
    saturday = date(2025, 1, 4)
    assert adjust_business_day(saturday, "FOLLOWING") == date(2025, 1, 6)
    assert adjust_business_day(saturday, "PRECEDING") == date(2025, 1, 3)

def test_invalid_settlement_is_rejected():
    with pytest.raises(ValueError, match="Settlement"):
        price_bond(terms("2030-01-15"), .05)

def test_unsupported_day_count_is_rejected():
    t = BondTerms.from_values("2020-01-15","2030-01-15","2025-01-15",.06,
                              day_count="ACT/ACT-ISDA")
    with pytest.raises(ValueError, match="day-count"):
        price_bond(t, .05)


def test_hybrid_baseline_uses_dated_convention_fields():
    import pandas as pd
    from src.models.hybrid import HybridValuationModel
    frame = pd.DataFrame([{
        "bond_id":"B1", "coupon_rate":.06, "years_to_maturity":5.0,
        "face_value":100.0, "benchmark_yield":.04, "credit_spread":.01,
        "issue_date":"2020-01-15", "maturity_date":"2030-01-15",
        "settlement_date":"2025-01-15", "coupon_frequency":2,
        "day_count":"ACT/365F", "business_day_convention":"UNADJUSTED"
    }])
    baseline = HybridValuationModel.baseline(frame)
    expected = price_bond(terms(), .05)["clean_price_per_100"]
    assert baseline[0] == pytest.approx(expected)

def test_partial_dated_terms_fail_closed():
    import pandas as pd
    from src.models.hybrid import HybridValuationModel
    frame = pd.DataFrame([{
        "bond_id":"B1", "coupon_rate":.06, "years_to_maturity":5.0,
        "face_value":100.0, "benchmark_yield":.04, "credit_spread":.01,
        "issue_date":"2020-01-15"
    }])
    with pytest.raises(ValueError, match="requires all dated fields"):
        HybridValuationModel.baseline(frame)
