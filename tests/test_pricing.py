"""Tests for Decimal reference pricer, yield solver, risk measures, Hypothesis, and QuantLib."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest
import QuantLib as ql
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine import (
    BondType,
    BusinessDayConvention,
    DayCount,
    Frequency,
    HolidayCalendar,
    accrued_interest,
    generate_schedule,
    load_term_sheet_dict,
    price_from_yield,
    round_display,
    yield_from_price,
)


def _to_ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def _to_ql_dc(dc: DayCount) -> ql.DayCounter:
    return {
        DayCount.THIRTY_360_BOND: ql.Thirty360(ql.Thirty360.BondBasis),
        DayCount.THIRTY_E_360: ql.Thirty360(ql.Thirty360.EurobondBasis),
        DayCount.ACT_360: ql.Actual360(),
        DayCount.ACT_365F: ql.Actual365Fixed(),
        DayCount.ACT_ACT_ISDA: ql.ActualActual(ql.ActualActual.ISDA),
        DayCount.ACT_ACT_ICMA: ql.ActualActual(ql.ActualActual.ISMA),
    }[dc]


def _to_ql_freq(freq: Frequency) -> int:
    return {
        Frequency.ANNUAL: ql.Annual,
        Frequency.SEMI_ANNUAL: ql.Semiannual,
        Frequency.QUARTERLY: ql.Quarterly,
        Frequency.MONTHLY: ql.Monthly,
    }[freq]


def _sample_bullet(
    *,
    issue: str = "2024-01-15",
    maturity: str = "2029-01-15",
    settlement: str = "2025-04-15",
    coupon: str = "0.06",
    freq: str = "semi_annual",
    dc: str = "30/360_BOND",
    bdc: str = "unadjusted",
    ex_div: int = 0,
) -> dict:
    return {
        "bond_id": "PR-TEST-01",
        "currency": "USD",
        "face_value": "1000.00",
        "issue_date": issue,
        "maturity_date": maturity,
        "settlement_date": settlement,
        "coupon_rate": coupon,
        "frequency": freq,
        "day_count": dc,
        "business_day_convention": bdc,
        "bond_type": "bullet",
        "ex_dividend_days": ex_div,
    }


def test_par_bond_on_coupon_date_and_dirty_equals_clean_plus_accrued() -> None:
    spec = load_term_sheet_dict(_sample_bullet(settlement="2025-07-15", coupon="0.06"))
    res = price_from_yield(spec, Decimal("0.06"))

    assert res.accrued_interest == Decimal("0")
    assert abs(res.clean_price - spec.face_value) < Decimal("1e-24")
    assert res.dirty_price == res.clean_price + res.accrued_interest
    assert round_display(res.clean_price, 2) == Decimal("1000.00")


def test_price_falls_as_yield_rises_and_round_trip() -> None:
    spec = load_term_sheet_dict(_sample_bullet())
    yields = [Decimal("-0.03"), Decimal("0.0"), Decimal("0.04"), Decimal("0.08"), Decimal("0.50"), Decimal("1.50")]
    prices = [price_from_yield(spec, y) for y in yields]

    for earlier, later in zip(prices[:-1], prices[1:]):
        assert earlier.dirty_price > later.dirty_price
        assert earlier.clean_price > later.clean_price

    for y, priced in zip(yields, prices):
        assert priced.dirty_price == priced.clean_price + priced.accrued_interest
        solved_from_clean = yield_from_price(spec, priced.clean_price, is_clean=True)
        solved_from_dirty = yield_from_price(spec, priced.dirty_price, is_clean=False)
        assert abs(solved_from_clean.ytm - y) < Decimal("1e-18")
        assert abs(solved_from_dirty.ytm - y) < Decimal("1e-18")


def test_one_day_before_maturity_and_negative_high_yields() -> None:
    spec = load_term_sheet_dict(
        _sample_bullet(issue="2024-01-15", maturity="2026-07-15", settlement="2026-07-14", dc="ACT/365F")
    )
    for y in (Decimal("-0.25"), Decimal("0.0"), Decimal("0.075"), Decimal("2.00")):
        res = price_from_yield(spec, y)
        solved = yield_from_price(spec, res.clean_price, is_clean=True)
        assert abs(solved.ytm - y) < Decimal("1e-16")


def test_ex_dividend_negative_accrued_and_zero_coupon_and_amortising() -> None:
    ex_spec = load_term_sheet_dict(_sample_bullet(settlement="2025-07-10", ex_div=7))
    acc = accrued_interest(ex_spec)
    assert acc < Decimal("0")
    res = price_from_yield(ex_spec, Decimal("0.06"))
    assert res.dirty_price == res.clean_price + res.accrued_interest
    assert abs(yield_from_price(ex_spec, res.clean_price, is_clean=True).ytm - Decimal("0.06")) < Decimal("1e-18")

    # Zero-coupon bond
    zcb = load_term_sheet_dict(
        {
            "bond_id": "ZCB-01",
            "currency": "USD",
            "face_value": "1000.00",
            "issue_date": "2024-01-15",
            "maturity_date": "2029-01-15",
            "settlement_date": "2025-01-15",
            "coupon_rate": "0",
            "frequency": "zero",
            "day_count": "ACT/365F",
            "business_day_convention": "unadjusted",
            "bond_type": "zero_coupon",
        }
    )
    z_res = price_from_yield(zcb, Decimal("0.05"))
    assert z_res.accrued_interest == Decimal("0")
    assert z_res.dirty_price == z_res.clean_price
    assert abs(yield_from_price(zcb, z_res.clean_price).ytm - Decimal("0.05")) < Decimal("1e-18")

    # Amortising bond: Macaulay duration < maturity and price->yield->price holds
    amort = load_term_sheet_dict(
        {
            "bond_id": "AMORT-01",
            "currency": "USD",
            "face_value": "1000.00",
            "issue_date": "2024-01-15",
            "maturity_date": "2026-01-15",
            "settlement_date": "2024-04-15",
            "coupon_rate": "0.06",
            "frequency": "semi_annual",
            "day_count": "30/360_BOND",
            "business_day_convention": "unadjusted",
            "bond_type": "amortising",
            "amortisation_schedule": [
                {"date": "2024-07-15", "principal": "250"},
                {"date": "2025-01-15", "principal": "250"},
                {"date": "2025-07-15", "principal": "250"},
                {"date": "2026-01-15", "principal": "250"},
            ],
        }
    )
    a_res = price_from_yield(amort, Decimal("0.07"))
    assert Decimal("0") < a_res.macaulay_duration < Decimal("1.5")
    assert a_res.convexity > Decimal("0")
    assert a_res.dv01 > Decimal("0")
    assert abs(yield_from_price(amort, a_res.clean_price).ytm - Decimal("0.07")) < Decimal("1e-18")


def test_invalid_yield_or_price_rejected() -> None:
    spec = load_term_sheet_dict(_sample_bullet())
    with pytest.raises(ValueError, match="compounding domain"):
        price_from_yield(spec, Decimal("-2.0"))
    with pytest.raises(ValueError, match="strictly positive"):
        yield_from_price(spec, Decimal("-50.0"), is_clean=False)


def test_feb29_eom_modified_following_vs_quantlib() -> None:
    # 2024-02-29 -> 2028-02-29 (4 years semi-annual EOM, modified_following)
    # 2024-08-31 (Sat) -> Modified Following moves to 2024-08-30 (Fri)
    # 2025-08-31 (Sun) -> Modified Following moves to 2025-08-29 (Fri)
    spec = load_term_sheet_dict(
        {
            "bond_id": "FEB29-EOM",
            "currency": "USD",
            "face_value": "1000.00",
            "issue_date": "2024-02-29",
            "maturity_date": "2028-02-29",
            "settlement_date": "2024-05-15",
            "coupon_rate": "0.05",
            "frequency": "semi_annual",
            "day_count": "ACT/ACT_ICMA",
            "business_day_convention": "modified_following",
            "bond_type": "bullet",
            "end_of_month": True,
        }
    )
    res = price_from_yield(spec, Decimal("0.055"))
    assert res.dirty_price == res.clean_price + res.accrued_interest
    assert abs(yield_from_price(spec, res.clean_price).ytm - Decimal("0.055")) < Decimal("1e-14")

    # Compare against QuantLib WeekendsOnly calendar.
    # Documented difference: under ACT/ACT_ICMA with BDA shifting a payment_date earlier
    # (e.g. 2024-08-31 Sat -> 2024-08-30 Fri), QuantLib's ActualActual(ISMA).yearFraction
    # splits the 1-2 days prior to refStart into a backward-extrapolated notional reference
    # period, whereas BondEngine divides (prev_pay -> cur_pay) by the current period's
    # reference length. On this 4y EOM bond the difference is ~0.00069 per 100 face (< 1e-3),
    # while non-ICMA day counts with BDA and all unadjusted ICMA bonds match within 1e-8.
    ql_sch = ql.Schedule(
        _to_ql_date(date(2024, 2, 29)),
        _to_ql_date(date(2028, 2, 29)),
        ql.Period(ql.Semiannual),
        ql.WeekendsOnly(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        True,
    )
    ql_dc = ql.ActualActual(ql.ActualActual.ISMA)
    ql_bond = ql.FixedRateBond(0, 1000.0, ql_sch, [0.05], ql_dc, ql.ModifiedFollowing)
    ql_settle = _to_ql_date(date(2024, 5, 15))
    ql_dirty = ql_bond.dirtyPrice(0.055, ql_dc, ql.Compounded, ql.Semiannual, ql_settle)
    assert abs(float(res.dirty_price) / 10.0 - ql_dirty) < 1e-3

    # With ACT/365F under the exact same Feb 29 EOM Modified Following schedule, parity is < 1e-8
    spec_365 = load_term_sheet_dict(
        {
            "bond_id": "FEB29-EOM-365",
            "currency": "USD",
            "face_value": "1000.00",
            "issue_date": "2024-02-29",
            "maturity_date": "2028-02-29",
            "settlement_date": "2024-05-15",
            "coupon_rate": "0.05",
            "frequency": "semi_annual",
            "day_count": "ACT/365F",
            "business_day_convention": "modified_following",
            "bond_type": "bullet",
            "end_of_month": True,
        }
    )
    res_365 = price_from_yield(spec_365, Decimal("0.055"))
    ql_dc_365 = ql.Actual365Fixed()
    ql_bond_365 = ql.FixedRateBond(0, 1000.0, ql_sch, [0.05], ql_dc_365, ql.ModifiedFollowing)
    ql_dirty_365 = ql_bond_365.dirtyPrice(0.055, ql_dc_365, ql.Compounded, ql.Semiannual, ql_settle)
    assert abs(float(res_365.dirty_price) / 10.0 - ql_dirty_365) < 1e-8


def test_thirty_360_mid_period_31st_settlement_matches_quantlib() -> None:
    # Regression test for CI Hypothesis discovery: settle on 31st (2024-08-31) with
    # 15th coupon dates under 30/360_BOND must conserve period days (46 + 134 = 180)
    # and match QuantLib CashFlows stepped discounting within 1e-8.
    spec = load_term_sheet_dict(
        {
            "bond_id": "30360-31ST",
            "currency": "USD",
            "face_value": "1000.00",
            "issue_date": "2024-01-15",
            "maturity_date": "2027-01-15",
            "settlement_date": "2024-08-31",
            "coupon_rate": "0.05",
            "frequency": "semi_annual",
            "day_count": "30/360_BOND",
            "business_day_convention": "unadjusted",
            "bond_type": "bullet",
        }
    )
    res = price_from_yield(spec, Decimal("0.06"))
    ql_dc = _to_ql_dc(DayCount.THIRTY_360_BOND)
    ql_sch = ql.Schedule(
        _to_ql_date(date(2024, 1, 15)),
        _to_ql_date(date(2027, 1, 15)),
        ql.Period(ql.Semiannual),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_bond = ql.FixedRateBond(0, 1000.0, ql_sch, [0.05], ql_dc, ql.Unadjusted)
    ql_settle = _to_ql_date(date(2024, 8, 31))
    ql_rate = ql.InterestRate(0.06, ql_dc, ql.Compounded, ql.Semiannual)
    assert abs(float(res.dirty_price) / 10.0 - ql_bond.dirtyPrice(0.06, ql_dc, ql.Compounded, ql.Semiannual, ql_settle)) < 1e-8
    assert abs(float(res.macaulay_duration) - ql.BondFunctions.duration(ql_bond, ql_rate, ql.Duration.Macaulay, ql_settle)) < 1e-8


@given(
    years=st.integers(min_value=1, max_value=15),
    freq=st.sampled_from([Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]),
    dc=st.sampled_from(
        [
            DayCount.THIRTY_360_BOND,
            DayCount.THIRTY_E_360,
            DayCount.ACT_360,
            DayCount.ACT_365F,
            DayCount.ACT_ACT_ISDA,
            DayCount.ACT_ACT_ICMA,
        ]
    ),
    coupon_bps=st.integers(min_value=0, max_value=1500),
    y_low_bps=st.integers(min_value=-200, max_value=1200),
    y_delta_bps=st.integers(min_value=10, max_value=600),
    settle_offset_days=st.integers(min_value=0, max_value=360),
)
@settings(max_examples=75, deadline=None)
def test_hypothesis_pricing_invariants_and_quantlib_crosscheck(
    years: int,
    freq: Frequency,
    dc: DayCount,
    coupon_bps: int,
    y_low_bps: int,
    y_delta_bps: int,
    settle_offset_days: int,
) -> None:
    issue = date(2024, 1, 15)
    maturity = date(2024 + years, 1, 15)
    # Keep settlement strictly before maturity
    max_offset = min(settle_offset_days, (maturity - issue).days - 1)
    settle = issue + timedelta(days=max_offset)

    coupon_dec = Decimal(coupon_bps) / Decimal(10000)
    y_low = Decimal(y_low_bps) / Decimal(10000)
    y_high = Decimal(y_low_bps + y_delta_bps) / Decimal(10000)

    spec = load_term_sheet_dict(
        {
            "bond_id": "HYP-01",
            "currency": "USD",
            "face_value": "1000.00",
            "issue_date": issue.isoformat(),
            "maturity_date": maturity.isoformat(),
            "settlement_date": settle.isoformat(),
            "coupon_rate": str(coupon_dec),
            "frequency": freq.value,
            "day_count": dc.value,
            "business_day_convention": "unadjusted",
            "bond_type": "bullet",
        }
    )

    p_low = price_from_yield(spec, y_low)
    p_high = price_from_yield(spec, y_high)

    # Core invariants
    assert p_low.dirty_price == p_low.clean_price + p_low.accrued_interest
    assert p_low.dirty_price > p_high.dirty_price
    assert p_low.clean_price > p_high.clean_price
    assert p_low.macaulay_duration > Decimal(0)
    assert p_low.modified_duration > Decimal(0)
    assert p_low.convexity > Decimal(0)
    assert p_low.dv01 > Decimal(0)

    # Price -> Yield -> Price round trip
    solved = yield_from_price(spec, p_low.clean_price, is_clean=True)
    assert abs(solved.ytm - y_low) < Decimal("1e-14")
    assert abs(solved.clean_price - p_low.clean_price) < Decimal("1e-12")

    # Cross-check against QuantLib FixedRateBond (per 100 face value)
    ql_cal = ql.NullCalendar()
    ql_dc = _to_ql_dc(dc)
    ql_freq = _to_ql_freq(freq)
    ql_sch = ql.Schedule(
        _to_ql_date(issue),
        _to_ql_date(maturity),
        ql.Period(ql_freq),
        ql_cal,
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_bond = ql.FixedRateBond(0, 1000.0, ql_sch, [float(coupon_dec)], ql_dc, ql.Unadjusted)
    ql_settle = _to_ql_date(settle)
    ql_rate = ql.InterestRate(float(y_low), ql_dc, ql.Compounded, ql_freq)

    ql_dirty = ql_bond.dirtyPrice(float(y_low), ql_dc, ql.Compounded, ql_freq, ql_settle)
    ql_clean = ql_bond.cleanPrice(float(y_low), ql_dc, ql.Compounded, ql_freq, ql_settle)
    ql_acc = ql_bond.accruedAmount(ql_settle)
    ql_mac = ql.BondFunctions.duration(ql_bond, ql_rate, ql.Duration.Macaulay, ql_settle)
    ql_mod = ql.BondFunctions.duration(ql_bond, ql_rate, ql.Duration.Modified, ql_settle)
    ql_conv = ql.BondFunctions.convexity(ql_bond, ql_rate, ql_settle)

    scale = float(spec.face_value) / 100.0
    assert abs(float(p_low.dirty_price) / scale - ql_dirty) < 1e-8
    assert abs(float(p_low.clean_price) / scale - ql_clean) < 1e-8
    assert abs(float(p_low.accrued_interest) / scale - ql_acc) < 1e-8
    assert abs(float(p_low.macaulay_duration) - ql_mac) < 1e-8
    assert abs(float(p_low.modified_duration) - ql_mod) < 1e-8
    assert abs(float(p_low.convexity) - ql_conv) < 1e-7
