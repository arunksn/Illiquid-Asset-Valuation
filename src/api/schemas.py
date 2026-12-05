from datetime import date
from pydantic import BaseModel, Field, ConfigDict

class ValuationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bond_id: str
    valuation_date: date
    coupon_rate: float = Field(ge=0, le=1)
    years_to_maturity: float = Field(gt=0)
    face_value: float = Field(gt=0)
    benchmark_yield: float = Field(ge=-0.20, le=1.0)
    credit_spread: float = Field(ge=0, le=1.0)
    credit_rating_score: float = Field(ge=1, le=10)
    days_since_last_trade: float = Field(ge=0)
    trades_30d: float = Field(ge=0)
    avg_volume_30d: float = Field(ge=0)
    bid_ask_spread_bps: float = Field(ge=0)
    issuer_leverage: float = Field(ge=0)
    interest_coverage: float = Field(ge=0)
    market_volatility: float = Field(ge=0)

class ValuationResponse(BaseModel):
    bond_id: str
    valuation_date: date
    estimated_price: float
    lower_90: float
    upper_90: float
    uncertainty_scale: float
    calibration_quantile: float
    model_version: str
    confidence_status: str
