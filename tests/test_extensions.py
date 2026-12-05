"""Tests for Phase 9 extensions: Callable/Puttable Yield-to-Worst and Floating-Rate Notes."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

from bondengine import (
    BusinessDayConvention,
    DayCount,
    EmbeddedOptionEvent,
    FRNSpec,
    Frequency,
    OptionType,
    discount_factor,
    discount_margin_from_price,
    load_market_data_file,
    load_term_sheet_dict,
    price_frn,
    yield_to_worst,
)


def test_callable_bond_yield_to_worst_premium_vs_discount() -> None:
    spec = load_term_sheet_dict(
        {
            "bond_id": "CALLABLE-01",
            "currency": "USD",
            "face_value": "1000.00",
            "issue_date": "2024-01-15",
            "maturity_date": "2031-01-15",
            "settlement_date": "2025-01-15",
            "coupon_rate": "0.08",
            "frequency": "semi_annual",
            "day_count": "30/360_BOND",
            "business_day_convention": "unadjusted",
            "bond_type": "bullet",
        }
    )
    calls = [
        EmbeddedOptionEvent(OptionType.CALL, date(2027, 1, 15), Decimal("1020.00")),
        EmbeddedOptionEvent(OptionType.CALL, date(2029, 1, 15), Decimal("1000.00")),
    ]

    # Trading well above call price (1080): YTW < YTM and worst workout is an early call
    prem = yield_to_worst(spec, Decimal("1080.00"), calls)
    assert prem.yield_to_worst < prem.ytm
    assert prem.worst_workout_type == "call"
    assert prem.worst_workout_date in (date(2027, 1, 15), date(2029, 1, 15))

    # Trading at discount (900): issuer will not call at 1000+; YTW equals YTM
    disc = yield_to_worst(spec, Decimal("900.00"), calls)
    assert disc.yield_to_worst == disc.ytm
    assert disc.worst_workout_type == "maturity"
    assert disc.worst_workout_date == date(2031, 1, 15)


def test_puttable_bond_yield_to_put() -> None:
    spec = load_term_sheet_dict(
        {
            "bond_id": "PUTTABLE-01",
            "currency": "USD",
            "face_value": "1000.00",
            "issue_date": "2024-01-15",
            "maturity_date": "2030-01-15",
            "settlement_date": "2025-01-15",
            "coupon_rate": "0.04",
            "frequency": "semi_annual",
            "day_count": "30/360_BOND",
            "business_day_convention": "unadjusted",
            "bond_type": "bullet",
        }
    )
    puts = [EmbeddedOptionEvent(OptionType.PUT, date(2027, 1, 15), Decimal("1000.00"))]
    # Discount bond (920): putting early at 1000 yields more than holding to maturity
    res = yield_to_worst(spec, Decimal("920.00"), puts)
    assert res.yield_to_put is not None
    assert res.yield_to_put > res.ytm
    assert res.best_put_date == date(2027, 1, 15)


def test_frn_reset_date_par_telescoping_and_discount_margin_roundtrip() -> None:
    market_path = Path(__file__).resolve().parents[1] / "data" / "sample_market_data.json"
    curve = load_market_data_file(market_path, max_age=timedelta_max())

    # On a reset date (settlement == issue), with current fixing == implied 0.5Y forward rate
    # and quoted_margin == discount_margin == 0, an FRN must price to EXACT PAR (1000.00)
    t_05 = Decimal(184) / Decimal(365)  # 2026-07-15 -> 2027-01-15 under ACT/365F
    df_05 = discount_factor(curve, t_05)
    implied_first_fixing = (Decimal(1) / df_05 - Decimal(1)) / t_05

    frn = FRNSpec(
        bond_id="FRN-PAR-01",
        currency="INR",
        face_value=Decimal("1000.00"),
        issue_date=date(2026, 7, 15),
        maturity_date=date(2031, 7, 15),
        settlement_date=date(2026, 7, 15),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCount.ACT_365F,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        quoted_margin=Decimal("0"),
        current_index_fixing=implied_first_fixing,
    )
    par_res = price_frn(frn, curve, discount_margin=Decimal("0"))
    assert par_res.accrued_interest == Decimal("0")
    assert abs(par_res.clean_price - Decimal("1000.00")) < Decimal("1e-12")

    # With +100 bps quoted margin and +150 bps discount margin -> discount below par + round-trip DM
    frn_spread = FRNSpec(
        bond_id="FRN-DM-01",
        currency="INR",
        face_value=Decimal("1000.00"),
        issue_date=date(2026, 7, 15),
        maturity_date=date(2031, 7, 15),
        settlement_date=date(2026, 10, 15),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCount.ACT_365F,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        quoted_margin=Decimal("0.0100"),
        current_index_fixing=Decimal("0.0640"),
        floor_rate=Decimal("0.0200"),
        cap_rate=Decimal("0.1500"),
    )
    priced = price_frn(frn_spread, curve, discount_margin=Decimal("0.0150"))
    assert priced.dirty_price == priced.clean_price + priced.accrued_interest
    assert priced.clean_price < Decimal("1000.00")

    solved_dm = discount_margin_from_price(frn_spread, curve, priced.clean_price)
    assert abs(solved_dm.discount_margin - Decimal("0.0150")) < Decimal("1e-12")


def timedelta_max():
    from datetime import timedelta

    return timedelta(days=3650)
