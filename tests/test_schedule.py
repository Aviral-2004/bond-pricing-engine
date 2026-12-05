"""Tests for cash-flow schedules, business-day adjustments, EOM, stubs, and amortisation."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from bondengine import (
    BusinessDayConvention,
    DayCount,
    Frequency,
    HolidayCalendar,
    StubType,
    adjust_business_day,
    generate_schedule,
    load_term_sheet_dict,
)


def _base_term_sheet() -> dict:
    return {
        "bond_id": "SCH-TEST-01",
        "currency": "USD",
        "face_value": "1000.00",
        "issue_date": "2024-01-15",
        "maturity_date": "2026-01-15",
        "settlement_date": "2024-07-15",
        "coupon_rate": "0.06",
        "frequency": "semi_annual",
        "day_count": "30/360_BOND",
        "business_day_convention": "following",
        "bond_type": "bullet",
    }


def test_business_day_adjustments_and_holiday_calendar() -> None:
    # 2026-01-31 is Saturday; Feb 2 (Mon) is business day, Jan 30 (Fri) is business day
    cal = HolidayCalendar(holidays=frozenset({date(2026, 2, 2)}))
    sat_eom = date(2026, 1, 31)

    assert adjust_business_day(sat_eom, BusinessDayConvention.FOLLOWING, cal) == date(2026, 2, 3)
    assert adjust_business_day(sat_eom, BusinessDayConvention.MODIFIED_FOLLOWING, cal) == date(2026, 1, 30)
    assert adjust_business_day(sat_eom, BusinessDayConvention.PRECEDING, cal) == date(2026, 1, 30)
    assert adjust_business_day(sat_eom, BusinessDayConvention.UNADJUSTED, cal) == sat_eom

    # Non-month-end holiday: Modified Following moves forward within same month
    fri_hol = date(2026, 1, 16)
    cal2 = HolidayCalendar(holidays=frozenset({fri_hol}))
    assert adjust_business_day(fri_hol, BusinessDayConvention.MODIFIED_FOLLOWING, cal2) == date(2026, 1, 19)


@pytest.mark.parametrize(
    ("freq", "expected_count", "expected_coupon"),
    [
        ("annual", 2, Decimal("60.00")),
        ("semi_annual", 4, Decimal("30.00")),
        ("quarterly", 8, Decimal("15.00")),
        ("monthly", 24, Decimal("5.00")),
    ],
)
def test_regular_frequencies_bullet_schedule(freq: str, expected_count: int, expected_coupon: Decimal) -> None:
    payload = _base_term_sheet()
    payload["frequency"] = freq
    spec = load_term_sheet_dict(payload)
    sch = generate_schedule(spec)

    assert len(sch.cash_flows) == expected_count
    for cf in sch.cash_flows[:-1]:
        assert cf.coupon_amount == expected_coupon
        assert cf.principal_amount == Decimal("0")
    assert sch.cash_flows[-1].coupon_amount == expected_coupon
    assert sch.cash_flows[-1].principal_amount == Decimal("1000.00")
    assert sum(cf.principal_amount for cf in sch.cash_flows) == spec.face_value


def test_eom_and_leap_year_feb_29() -> None:
    payload = _base_term_sheet()
    payload.update(
        {
            "issue_date": "2024-02-29",
            "maturity_date": "2026-02-28",
            "settlement_date": "2024-08-31",
            "frequency": "semi_annual",
            "end_of_month": True,
            "business_day_convention": "unadjusted",
        }
    )
    # Note: rolling backward from 2026-02-28 with eom=True hits 2025-08-31, 2025-02-28, 2024-08-31, 2024-02-29!
    spec = load_term_sheet_dict(payload)
    sch = generate_schedule(spec)
    accrual_ends = [cf.accrual_end for cf in sch.cash_flows]
    assert accrual_ends == [
        date(2024, 8, 31),
        date(2025, 2, 28),
        date(2025, 8, 31),
        date(2026, 2, 28),
    ]
    assert sch.cash_flows[0].accrual_start == date(2024, 2, 29)


def test_short_and_long_front_stubs_with_icma() -> None:
    # Short front: 2024-04-15 -> 2024-07-15 (3 months), then 2025-01-15, 2025-07-15
    short_payload = _base_term_sheet()
    short_payload.update(
        {
            "issue_date": "2024-04-15",
            "maturity_date": "2025-07-15",
            "settlement_date": "2024-05-01",
            "stub_type": "short_front",
            "first_coupon_date": "2024-07-15",
            "day_count": "ACT/ACT_ICMA",
        }
    )
    short_sch = generate_schedule(load_term_sheet_dict(short_payload))
    assert [cf.accrual_end for cf in short_sch.cash_flows] == [
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
    ]
    # Notional ref period [2024-01-15, 2024-07-15] has 182 days; stub has 91 days -> exactly half coupon (15.00)
    assert short_sch.cash_flows[0].coupon_amount == Decimal("15")
    assert short_sch.cash_flows[1].coupon_amount == Decimal("30")

    # Long front: 2024-04-15 -> 2025-01-15 (9 months), then 2025-07-15
    long_payload = _base_term_sheet()
    long_payload.update(
        {
            "issue_date": "2024-04-15",
            "maturity_date": "2025-07-15",
            "settlement_date": "2024-05-01",
            "stub_type": "long_front",
            "first_coupon_date": "2025-01-15",
            "day_count": "ACT/ACT_ICMA",
        }
    )
    long_sch = generate_schedule(load_term_sheet_dict(long_payload))
    assert [cf.accrual_end for cf in long_sch.cash_flows] == [
        date(2025, 1, 15),
        date(2025, 7, 15),
    ]
    # [2024-04-15, 2024-07-15] (91/182 -> 0.25 yr) + [2024-07-15, 2025-01-15] (0.5 yr) = 0.75 yr -> 45.00
    assert long_sch.cash_flows[0].coupon_amount == Decimal("45")


def test_short_and_long_back_stubs() -> None:
    short_back = _base_term_sheet()
    short_back.update(
        {
            "issue_date": "2024-01-15",
            "maturity_date": "2025-10-15",
            "settlement_date": "2024-02-01",
            "stub_type": "short_back",
            "penultimate_coupon_date": "2025-07-15",
        }
    )
    sb_sch = generate_schedule(load_term_sheet_dict(short_back))
    assert [cf.accrual_end for cf in sb_sch.cash_flows] == [
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
        date(2025, 10, 15),
    ]
    assert sb_sch.cash_flows[-1].coupon_amount == Decimal("15.00")

    long_back = _base_term_sheet()
    long_back.update(
        {
            "issue_date": "2024-01-15",
            "maturity_date": "2025-10-15",
            "settlement_date": "2024-02-01",
            "stub_type": "long_back",
            "penultimate_coupon_date": "2025-01-15",
        }
    )
    lb_sch = generate_schedule(load_term_sheet_dict(long_back))
    assert [cf.accrual_end for cf in lb_sch.cash_flows] == [
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 10, 15),
    ]
    assert lb_sch.cash_flows[-1].coupon_amount == Decimal("45.00")


def test_amortising_and_zero_coupon_schedules() -> None:
    amort_payload = _base_term_sheet()
    amort_payload.update(
        {
            "bond_type": "amortising",
            "amortisation_schedule": [
                {"date": "2024-07-15", "principal": "250.00"},
                {"date": "2025-01-15", "principal": "250.00"},
                {"date": "2025-07-15", "principal": "250.00"},
                {"date": "2026-01-15", "principal": "250.00"},
            ],
        }
    )
    sch = generate_schedule(load_term_sheet_dict(amort_payload))
    assert [cf.remaining_principal for cf in sch.cash_flows] == [
        Decimal("1000.00"),
        Decimal("750.00"),
        Decimal("500.00"),
        Decimal("250.00"),
    ]
    assert [cf.coupon_amount for cf in sch.cash_flows] == [
        Decimal("30.00"),
        Decimal("22.50"),
        Decimal("15.00"),
        Decimal("7.50"),
    ]
    assert sum(cf.principal_amount for cf in sch.cash_flows) == Decimal("1000.00")

    zcb_payload = _base_term_sheet()
    zcb_payload.update({"bond_type": "zero_coupon", "coupon_rate": "0", "frequency": "zero"})
    zcb_sch = generate_schedule(load_term_sheet_dict(zcb_payload))
    assert len(zcb_sch.cash_flows) == 1
    assert zcb_sch.cash_flows[0].coupon_amount == Decimal("0")
    assert zcb_sch.cash_flows[0].principal_amount == Decimal("1000.00")


def test_rejects_irregular_dates_without_stub_and_misaligned_amortisation() -> None:
    bad_stub = _base_term_sheet()
    bad_stub["issue_date"] = "2024-02-01"
    with pytest.raises(ValueError, match="irregular"):
        generate_schedule(load_term_sheet_dict(bad_stub))

    bad_amort = _base_term_sheet()
    bad_amort.update(
        {
            "bond_type": "amortising",
            "amortisation_schedule": [
                {"date": "2024-08-01", "principal": "500.00"},
                {"date": "2026-01-15", "principal": "500.00"},
            ],
        }
    )
    with pytest.raises(ValueError, match="does not match any scheduled coupon date"):
        generate_schedule(load_term_sheet_dict(bad_amort))
