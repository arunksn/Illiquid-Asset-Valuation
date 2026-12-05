import numpy as np
import pandas as pd
import pytest
from src.ingestion.synthetic import generate_synthetic_data
from src.features.build import build_features, build_risk_features, RISK_FEATURES

def test_risk_features_are_finite_and_present():
    frame = generate_synthetic_data(300).iloc[:25].copy()
    risk = build_risk_features(frame)
    assert list(risk.columns) == RISK_FEATURES
    assert np.isfinite(risk.to_numpy()).all()
    assert (risk["modified_duration"] > 0).all()
    assert (risk["dv01_per_100"] > 0).all()

def test_feature_builder_supports_controlled_ablation():
    frame = generate_synthetic_data(300).iloc[:20].copy()
    base = build_features(frame, include_risk=False)
    enhanced = build_features(frame, include_risk=True)
    assert set(RISK_FEATURES).isdisjoint(base.columns)
    assert set(RISK_FEATURES).issubset(enhanced.columns)
    assert len(enhanced.columns) == len(base.columns) + len(RISK_FEATURES)

def test_partial_dated_fields_rejected_for_risk_features():
    frame = generate_synthetic_data(300).iloc[:2].copy()
    frame["issue_date"] = "2020-01-01"
    with pytest.raises(ValueError, match="all dated fields"):
        build_risk_features(frame)

def test_dated_risk_features_use_bond_engine():
    frame = pd.DataFrame([{
        "bond_id":"DATED-1", "coupon_rate":.06, "years_to_maturity":5.0,
        "face_value":100.0, "benchmark_yield":.04, "credit_spread":.01,
        "credit_rating_score":5, "days_since_last_trade":10, "trades_30d":4,
        "avg_volume_30d":100000, "bid_ask_spread_bps":30,
        "issuer_leverage":2.5, "interest_coverage":4.0, "market_volatility":.12,
        "issue_date":"2020-01-15", "maturity_date":"2030-01-15",
        "settlement_date":"2025-01-15", "coupon_frequency":2,
        "day_count":"ACT/365F", "business_day_convention":"UNADJUSTED"
    }])
    risk = build_risk_features(frame)
    assert risk.loc[0, "modified_duration"] > 0
    assert risk.loc[0, "convexity"] > 0


def test_base_features_identical_between_ablation_variants():
    frame = generate_synthetic_data(300).iloc[:12].copy()
    base = build_features(frame, include_risk=False)
    enhanced = build_features(frame, include_risk=True)
    assert base.equals(enhanced[base.columns])
