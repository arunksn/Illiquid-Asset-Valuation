"""Leakage-conscious financial feature construction."""
import numpy as np
import pandas as pd
from src.ingestion.schema import NUMERIC_FEATURES
from src.pricing.dcf import dcf_price
from src.pricing.bond import BondTerms, price_and_risk

BASE_MODEL_FEATURES = NUMERIC_FEATURES + ["log_volume"]
RISK_FEATURES = ["macaulay_duration", "modified_duration", "convexity", "dv01_per_100"]

def _risk_from_legacy_terms(row, bump=1e-4):
    """Numerically derive risk sensitivities from the transparent DCF baseline."""
    def price(y):
        return dcf_price(
            row.coupon_rate, row.years_to_maturity, row.face_value,
            row.benchmark_yield + (y - row.benchmark_yield - row.credit_spread),
            row.credit_spread, 0.0
        )
    y = float(row.benchmark_yield + row.credit_spread)
    p0 = price(y)
    p_up, p_down = price(y + bump), price(y - bump)
    if p0 <= 0:
        raise ValueError("Cannot derive risk features from a non-positive baseline price")
    modified = (p_down - p_up) / (2.0 * p0 * bump)
    convexity = (p_down + p_up - 2.0 * p0) / (p0 * bump * bump)
    macaulay = modified * (1.0 + y)
    dv01 = (p_down - p_up) / 2.0
    return macaulay, modified, convexity, dv01

def build_risk_features(frame: pd.DataFrame) -> pd.DataFrame:
    dated = {"issue_date", "maturity_date", "settlement_date"}
    present = dated.intersection(frame.columns)
    if present and present != dated:
        raise ValueError(f"Risk features require all dated fields: {sorted(dated)}")

    rows = []
    for row in frame.to_dict(orient="records"):
        if present == dated:
            frequency = int(row.get("coupon_frequency", 2))
            day_count = row.get("day_count", "ACT/365F")
            bdc = row.get("business_day_convention", "UNADJUSTED")
            terms = BondTerms.from_values(
                row["issue_date"], row["maturity_date"], row["settlement_date"],
                row["coupon_rate"], row["face_value"], frequency, day_count, bdc
            )
            y = float(row["benchmark_yield"]) + float(row["credit_spread"])
            risk = price_and_risk(terms, y)
            values = (
                risk["macaulay_duration"], risk["modified_duration"],
                risk["convexity"], risk["dv01"] / terms.face_value * 100.0
            )
        else:
            from types import SimpleNamespace
            r = SimpleNamespace(**row)
            values = _risk_from_legacy_terms(r)
        rows.append(values)

    result = pd.DataFrame(rows, columns=RISK_FEATURES, index=frame.index)
    arr = result.to_numpy(dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError("Derived risk features must be finite")
    return result

def build_features(frame: pd.DataFrame, include_risk: bool = True) -> pd.DataFrame:
    x = frame[NUMERIC_FEATURES].copy()
    x["log_volume"] = np.log1p(x["avg_volume_30d"].clip(lower=0))
    x = x[BASE_MODEL_FEATURES]
    if include_risk:
        risk = build_risk_features(frame)
        x = pd.concat([x, risk], axis=1)
    return x.replace([np.inf, -np.inf], np.nan).fillna(0.0)
