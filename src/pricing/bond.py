"""Convention-explicit fixed-rate bond pricing engine.

Supported day counts: ACT/365F, ACT/360, 30/360 US.
Supported coupon frequencies: 1, 2, 4, 12.
Business-day adjustment: Following, Preceding, Unadjusted; weekends only.
No holiday calendar, stubs beyond regular backward schedule, embedded options,
credit default/recovery, or curve bootstrapping are implied by this module.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from datetime import date, timedelta
import calendar
import math

SUPPORTED_DAY_COUNTS = {"ACT/365F", "ACT/360", "30/360"}
SUPPORTED_FREQUENCIES = {1, 2, 4, 12}
SUPPORTED_BDC = {"FOLLOWING", "PRECEDING", "UNADJUSTED"}

def _as_date(value) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))

def _add_months(d: date, months: int) -> date:
    month_index = d.year * 12 + (d.month - 1) + months
    year, month0 = divmod(month_index, 12)
    month = month0 + 1
    day = min(d.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)

def adjust_business_day(d: date, convention: str) -> date:
    convention = convention.upper()
    if convention not in SUPPORTED_BDC:
        raise ValueError(f"Unsupported business-day convention: {convention}")
    if convention == "UNADJUSTED" or d.weekday() < 5:
        return d
    step = 1 if convention == "FOLLOWING" else -1
    while d.weekday() >= 5:
        d += timedelta(days=step)
    return d

def year_fraction(start: date, end: date, convention: str) -> float:
    if end < start:
        return -year_fraction(end, start, convention)
    convention = convention.upper()
    days = (end - start).days
    if convention == "ACT/365F":
        return days / 365.0
    if convention == "ACT/360":
        return days / 360.0
    if convention == "30/360":
        d1 = min(start.day, 30)
        d2 = end.day
        if d1 == 30:
            d2 = min(d2, 30)
        return ((end.year-start.year)*360 + (end.month-start.month)*30 + d2-d1) / 360.0
    raise ValueError(f"Unsupported day-count convention: {convention}")

def coupon_schedule(maturity_date: date, frequency: int, issue_date: date):
    if frequency not in SUPPORTED_FREQUENCIES:
        raise ValueError(f"Coupon frequency must be one of {sorted(SUPPORTED_FREQUENCIES)}")
    months = 12 // frequency
    dates = [maturity_date]
    cursor = maturity_date
    while True:
        previous = _add_months(cursor, -months)
        if previous <= issue_date:
            break
        dates.append(previous)
        cursor = previous
    dates.append(issue_date)
    dates = sorted(set(dates))
    return dates

@dataclass(frozen=True)
class BondTerms:
    issue_date: date
    maturity_date: date
    settlement_date: date
    coupon_rate: float
    face_value: float = 100.0
    frequency: int = 2
    day_count: str = "ACT/365F"
    business_day_convention: str = "UNADJUSTED"

    @classmethod
    def from_values(cls, issue_date, maturity_date, settlement_date, coupon_rate,
                    face_value=100.0, frequency=2, day_count="ACT/365F",
                    business_day_convention="UNADJUSTED"):
        return cls(_as_date(issue_date), _as_date(maturity_date), _as_date(settlement_date),
                   float(coupon_rate), float(face_value), int(frequency),
                   str(day_count).upper(), str(business_day_convention).upper())

    def validate(self):
        vals = [self.coupon_rate, self.face_value]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("Coupon rate and face value must be finite")
        if self.face_value <= 0 or self.coupon_rate < 0 or self.coupon_rate > 1:
            raise ValueError("Face value must be positive and coupon rate in [0, 1]")
        if self.issue_date >= self.maturity_date:
            raise ValueError("Issue date must precede maturity date")
        if not (self.issue_date <= self.settlement_date < self.maturity_date):
            raise ValueError("Settlement must be on/after issue and before maturity")
        if self.frequency not in SUPPORTED_FREQUENCIES:
            raise ValueError(f"Coupon frequency must be one of {sorted(SUPPORTED_FREQUENCIES)}")
        if self.day_count not in SUPPORTED_DAY_COUNTS:
            raise ValueError(f"Unsupported day-count convention: {self.day_count}")
        if self.business_day_convention not in SUPPORTED_BDC:
            raise ValueError(f"Unsupported business-day convention: {self.business_day_convention}")

def _periods(terms: BondTerms):
    dates = coupon_schedule(terms.maturity_date, terms.frequency, terms.issue_date)
    result = []
    for start, end in zip(dates[:-1], dates[1:]):
        pay_date = adjust_business_day(end, terms.business_day_convention)
        accrual = year_fraction(start, end, terms.day_count)
        if pay_date > terms.settlement_date:
            result.append((start, end, pay_date, accrual))
    if not result:
        raise ValueError("No future cash flows after settlement")
    return result

def accrued_interest(terms: BondTerms) -> float:
    terms.validate()
    dates = coupon_schedule(terms.maturity_date, terms.frequency, terms.issue_date)
    previous = max(d for d in dates if d <= terms.settlement_date)
    following = min(d for d in dates if d > terms.settlement_date)
    elapsed = year_fraction(previous, terms.settlement_date, terms.day_count)
    full = year_fraction(previous, following, terms.day_count)
    coupon = terms.face_value * terms.coupon_rate * full
    return float(coupon * elapsed / full)

def _dirty_price(terms: BondTerms, annual_yield: float) -> float:
    if not math.isfinite(annual_yield) or annual_yield <= -terms.frequency:
        raise ValueError("Yield must be finite and greater than -coupon frequency")
    total = 0.0
    for _, _, pay_date, accrual in _periods(terms):
        t = year_fraction(terms.settlement_date, pay_date, terms.day_count)
        cashflow = terms.face_value * terms.coupon_rate * accrual
        if pay_date >= terms.maturity_date or pay_date == adjust_business_day(
            terms.maturity_date, terms.business_day_convention
        ):
            cashflow += terms.face_value
        exponent = terms.frequency * t
        total += cashflow / ((1.0 + annual_yield / terms.frequency) ** exponent)
    return float(total)

def price_bond(terms: BondTerms, annual_yield: float) -> dict:
    """Return clean/dirty price and accrued interest in currency units."""
    terms.validate()
    dirty = _dirty_price(terms, annual_yield)
    accrued = accrued_interest(terms)
    clean = dirty - accrued
    return {
        "clean_price": clean,
        "dirty_price": dirty,
        "accrued_interest": accrued,
        "clean_price_per_100": clean / terms.face_value * 100.0,
        "dirty_price_per_100": dirty / terms.face_value * 100.0,
    }

def yield_to_maturity(terms: BondTerms, clean_market_price: float,
                      tolerance: float = 1e-12, max_iterations: int = 200) -> float:
    """Solve annual nominal YTM compounded at coupon frequency using bisection."""
    terms.validate()
    if not math.isfinite(clean_market_price) or clean_market_price <= 0:
        raise ValueError("Clean market price must be finite and positive")
    dirty_target = clean_market_price + accrued_interest(terms)
    lo, hi = -terms.frequency + 1e-10, 2.0
    f_lo = _dirty_price(terms, lo) - dirty_target
    f_hi = _dirty_price(terms, hi) - dirty_target
    expansions = 0
    while f_lo * f_hi > 0 and expansions < 20:
        hi = hi * 2 + 1
        f_hi = _dirty_price(terms, hi) - dirty_target
        expansions += 1
    if f_lo * f_hi > 0:
        raise ValueError("Could not bracket a yield for the supplied price")
    for _ in range(max_iterations):
        mid = (lo + hi) / 2
        f_mid = _dirty_price(terms, mid) - dirty_target
        if abs(f_mid) <= tolerance or (hi - lo) <= tolerance:
            return float(mid)
        if f_lo * f_mid > 0:
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return float((lo + hi) / 2)

def risk_measures(terms: BondTerms, annual_yield: float, bump: float = 1e-4) -> dict:
    """Macaulay/modified duration, convexity and DV01 from symmetric repricing."""
    if bump <= 0 or not math.isfinite(bump):
        raise ValueError("Yield bump must be finite and positive")
    p0 = _dirty_price(terms, annual_yield)
    p_up = _dirty_price(terms, annual_yield + bump)
    p_down = _dirty_price(terms, annual_yield - bump)
    modified = (p_down - p_up) / (2.0 * p0 * bump)
    convexity = (p_down + p_up - 2.0 * p0) / (p0 * bump * bump)
    macaulay = modified * (1.0 + annual_yield / terms.frequency)
    return {
        "macaulay_duration": float(macaulay),
        "modified_duration": float(modified),
        "convexity": float(convexity),
        "dv01": float((p_down - p_up) / 2.0),
        "price": float(p0),
    }

def price_and_risk(terms: BondTerms, annual_yield: float) -> dict:
    return {**price_bond(terms, annual_yield),
            **risk_measures(terms, annual_yield)}
