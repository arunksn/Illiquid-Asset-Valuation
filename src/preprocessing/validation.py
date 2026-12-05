import pandas as pd
import numpy as np
from src.ingestion.schema import REQUIRED_COLUMNS, NUMERIC_FEATURES

def validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    out = frame.copy()
    out["bond_id"] = out["bond_id"].astype("string").str.strip()
    if out["bond_id"].isna().any() or out["bond_id"].eq("").any():
        raise ValueError("bond_id must be non-empty")
    out["observation_date"] = pd.to_datetime(out["observation_date"], errors="coerce")
    if out["observation_date"].isna().any():
        raise ValueError("observation_date contains invalid timestamps")
    for col in NUMERIC_FEATURES + ["observed_price"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    numeric = out[NUMERIC_FEATURES + ["observed_price"]]
    if numeric.isna().any().any():
        raise ValueError("Required numeric fields contain missing/non-numeric values")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Required numeric fields must be finite")
    if (out["face_value"] <= 0).any() or (out["years_to_maturity"] <= 0).any():
        raise ValueError("face_value and years_to_maturity must be positive")
    if (out["observed_price"] <= 0).any():
        raise ValueError("observed_price must be positive")
    nonnegative = ["credit_spread", "days_since_last_trade", "trades_30d",
                   "avg_volume_30d", "bid_ask_spread_bps", "issuer_leverage",
                   "interest_coverage", "market_volatility"]
    if (out[nonnegative] < 0).any().any():
        raise ValueError("Credit, liquidity, leverage, coverage and volatility fields must be non-negative")
    if out.duplicated(["bond_id", "observation_date"]).any():
        raise ValueError("Duplicate bond_id/observation_date observations are not allowed")
    if ((out["coupon_rate"] < 0) | (out["coupon_rate"] > 1)).any():
        raise ValueError("coupon_rate must be a decimal fraction in [0, 1]")
    if ((out["credit_rating_score"] < 1) | (out["credit_rating_score"] > 10)).any():
        raise ValueError("credit_rating_score must use the documented numeric scale [1, 10]")
    if ((out["benchmark_yield"] < -0.2) | (out["benchmark_yield"] > 1)).any():
        raise ValueError("benchmark_yield outside supported range")
    return out.sort_values("observation_date").reset_index(drop=True)
