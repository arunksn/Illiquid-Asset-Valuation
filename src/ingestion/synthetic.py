import numpy as np
import pandas as pd

def generate_synthetic_data(rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Create deterministic demo observations; not representative market data."""
    if rows < 300:
        raise ValueError("rows must be at least 300 for train/calibration/test splits")
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=rows, freq="D")
    coupon = rng.uniform(0.035, 0.13, rows)
    maturity = rng.uniform(0.25, 12.0, rows)
    face = np.full(rows, 100.0)
    benchmark = np.clip(0.045 + 0.012*np.sin(np.arange(rows)/260) + rng.normal(0, .004, rows), .015, .10)
    rating = rng.integers(1, 9, rows)
    credit_spread = 0.004 + rating*0.0024 + rng.uniform(0, .008, rows)
    days_stale = np.clip(rng.exponential(22, rows), 0, 180)
    trades = rng.poisson(np.maximum(0.4, 8 - days_stale/20))
    volume = rng.lognormal(11.0 - days_stale/100, .8, rows)
    bidask = np.clip(12 + days_stale*1.4 + (9-rating)*5 + rng.normal(0, 10, rows), 3, 400)
    leverage = np.clip(rng.normal(2.8 + rating*.12, .8, rows), .2, 9)
    coverage = np.clip(rng.normal(5.8 - rating*.45, 1.4, rows), .2, 15)
    volatility = np.clip(rng.normal(.14 + days_stale/1000, .04, rows), .04, .45)

    # Transparent simplified annual-cash-flow DCF proxy used to create a learnable target.
    liquidity_premium = np.clip((days_stale/365)*.012 + bidask/10000, 0, .025)
    discount = benchmark + credit_spread + liquidity_premium
    full_periods = np.floor(maturity).astype(int)
    base = np.zeros(rows)
    for t in range(1, int(np.ceil(maturity.max())) + 1):
        active = full_periods >= t
        base[active] += coupon[active]*100 / np.power(1 + discount[active], t)
    stub = maturity - full_periods
    base += (100 + coupon*100*stub) / np.power(1 + discount, maturity)
    structural = (
        -0.22*(rating-4) - 0.018*days_stale
        + 0.000012*np.log1p(volume)*100
        + 0.035*(coverage-4)
        - 0.12*(leverage-3)
    )
    noise_scale = .12 + days_stale*.006 + bidask*.0015 + volatility*1.5
    observed = np.clip(base + structural + rng.normal(0, noise_scale), 45, 125)

    return pd.DataFrame({
        "bond_id": [f"DEMO-{i:06d}" for i in range(rows)],
        "issuer_id": [f"ISSUER-{i % 250:04d}" for i in range(rows)],
        "observation_date": dates.astype(str),
        "coupon_rate": coupon, "years_to_maturity": maturity, "face_value": face,
        "benchmark_yield": benchmark, "credit_spread": credit_spread,
        "credit_rating_score": rating, "days_since_last_trade": days_stale,
        "trades_30d": trades, "avg_volume_30d": volume,
        "bid_ask_spread_bps": bidask, "issuer_leverage": leverage,
        "interest_coverage": coverage, "market_volatility": volatility,
        "observed_price": observed
    })
