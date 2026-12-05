REQUIRED_COLUMNS = [
    "bond_id", "observation_date", "coupon_rate", "years_to_maturity",
    "face_value", "benchmark_yield", "credit_spread", "credit_rating_score",
    "days_since_last_trade", "trades_30d", "avg_volume_30d",
    "bid_ask_spread_bps", "issuer_leverage", "interest_coverage",
    "market_volatility", "observed_price"
]

NUMERIC_FEATURES = [
    "coupon_rate", "years_to_maturity", "face_value", "benchmark_yield",
    "credit_spread", "credit_rating_score", "days_since_last_trade",
    "trades_30d", "avg_volume_30d", "bid_ask_spread_bps",
    "issuer_leverage", "interest_coverage", "market_volatility"
]
