from src.pricing.bond import BondTerms, price_and_risk, yield_to_maturity

terms = BondTerms.from_values(
    issue_date="2020-01-15",
    maturity_date="2030-01-15",
    settlement_date="2025-01-15",
    coupon_rate=0.06,
    face_value=100.0,
    frequency=2,
    day_count="ACT/365F",
    business_day_convention="UNADJUSTED",
)
market_yield = 0.05
result = price_and_risk(terms, market_yield)
print("Price and risk:", result)
print("Recovered YTM:", yield_to_maturity(terms, result["clean_price"]))
