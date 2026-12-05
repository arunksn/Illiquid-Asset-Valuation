import math

def dcf_price(coupon_rate: float, years_to_maturity: float, face_value: float,
              benchmark_yield: float, credit_spread: float,
              liquidity_premium: float = 0.0) -> float:
    """
    Simplified annual-period DCF, quoted per 100 face value.

    Assumptions: annual coupon frequency, flat annual effective discount rate,
    no default/recovery, no embedded options, and proportional final stub coupon.
    This is a transparent baseline, not a complete market convention engine.
    """
    vals = [coupon_rate, years_to_maturity, face_value, benchmark_yield,
            credit_spread, liquidity_premium]
    if not all(math.isfinite(float(v)) for v in vals):
        raise ValueError("All pricing inputs must be finite")
    if years_to_maturity <= 0 or face_value <= 0 or coupon_rate < 0:
        raise ValueError("Maturity and face value must be positive; coupon non-negative")
    y = benchmark_yield + credit_spread + liquidity_premium
    if y <= -0.95:
        raise ValueError("Discount rate is outside supported range")

    full_periods = int(math.floor(years_to_maturity))
    stub = years_to_maturity - full_periods
    coupon_cashflow = face_value * coupon_rate
    price = 0.0

    for period in range(1, full_periods + 1):
        cashflow = coupon_cashflow
        if period == full_periods and stub == 0:
            cashflow += face_value
        price += cashflow / ((1.0 + y) ** period)

    if stub > 1e-12:
        final_cashflow = coupon_cashflow * stub + face_value
        price += final_cashflow / ((1.0 + y) ** years_to_maturity)
    elif full_periods == 0:
        # Defensive: positive maturity smaller than one year is handled by stub above.
        price += face_value / ((1.0 + y) ** years_to_maturity)

    return float(price / face_value * 100.0)
