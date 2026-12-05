"""Unit, boundary, Hypothesis, and QuantLib cross-check tests for day counts."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import pytest
import QuantLib as ql
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine import DayCount, Frequency, day_count_numerator, year_fraction


def _to_ql_date(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def test_thirty_360_bond_vs_eurobond_boundaries() -> None:
    # Feb 28/29 to Mar 31 differentiates 30/360 Bond Basis vs 30E/360
    d_feb28 = date(2024, 2, 28)
    d_feb29 = date(2024, 2, 29)
    d_mar31 = date(2024, 3, 31)

    assert day_count_numerator(d_feb28, d_mar31, DayCount.THIRTY_360_BOND) == 33
    assert day_count_numerator(d_feb28, d_mar31, DayCount.THIRTY_E_360) == 32
    assert day_count_numerator(d_feb29, d_mar31, DayCount.THIRTY_360_BOND) == 32
    assert day_count_numerator(d_feb29, d_mar31, DayCount.THIRTY_E_360) == 31

    # Jan 30 to Mar 31: both yield 60 days
    assert day_count_numerator(date(2024, 1, 30), d_mar31, DayCount.THIRTY_360_BOND) == 60
    assert day_count_numerator(date(2024, 1, 30), d_mar31, DayCount.THIRTY_E_360) == 60

    # Jan 31 to Feb 29 (leap year): d1 becomes 30, d2 remains 29 -> 29 days
    assert day_count_numerator(date(2024, 1, 31), d_feb29, DayCount.THIRTY_360_BOND) == 29
    assert day_count_numerator(date(2024, 1, 31), d_feb29, DayCount.THIRTY_E_360) == 29


def test_act_360_and_act_365f_leap_year() -> None:
    start = date(2024, 1, 1)
    end = date(2025, 1, 1)  # 2024 is a leap year (366 days)
    assert year_fraction(start, end, DayCount.ACT_360) == Decimal(366) / Decimal(360)
    assert year_fraction(start, end, DayCount.ACT_365F) == Decimal(366) / Decimal(365)


def test_act_act_isda_cross_year_leap_boundary() -> None:
    start = date(2023, 12, 30)
    end = date(2024, 1, 2)
    expected = Decimal(2) / Decimal(365) + Decimal(1) / Decimal(366)
    assert year_fraction(start, end, DayCount.ACT_ACT_ISDA) == expected

    # Multi-year span crossing 2023 (365), 2024 (366), 2025 (365)
    yf_multi = year_fraction(date(2023, 7, 1), date(2025, 7, 1), DayCount.ACT_ACT_ISDA)
    expected_multi = Decimal(184) / Decimal(365) + Decimal(1) + Decimal(181) / Decimal(365)
    assert yf_multi == expected_multi


def test_act_act_icma_regular_and_errors() -> None:
    # Semi-annual regular period: Jan 15, 2024 -> Jul 15, 2024 (182 days)
    ref_s = date(2024, 1, 15)
    ref_e = date(2024, 7, 15)
    assert year_fraction(
        ref_s, ref_e, DayCount.ACT_ACT_ICMA, ref_start=ref_s, ref_end=ref_e, frequency=Frequency.SEMI_ANNUAL
    ) == Decimal("0.5")

    # Halfway accrued on Apr 15, 2024 (91 days)
    assert year_fraction(
        ref_s,
        date(2024, 4, 15),
        DayCount.ACT_ACT_ICMA,
        ref_start=ref_s,
        ref_end=ref_e,
        frequency=Frequency.SEMI_ANNUAL,
    ) == Decimal("0.25")

    with pytest.raises(ValueError, match="ACT/ACT_ICMA requires"):
        year_fraction(ref_s, ref_e, DayCount.ACT_ACT_ICMA)

    with pytest.raises(ValueError, match="positive coupon frequency"):
        year_fraction(
            ref_s, ref_e, DayCount.ACT_ACT_ICMA, ref_start=ref_s, ref_end=ref_e, frequency=Frequency.ZERO
        )


def test_zero_and_reversed_dates() -> None:
    d = date(2024, 2, 29)
    for conv in DayCount:
        if conv == DayCount.ACT_ACT_ICMA:
            assert (
                year_fraction(
                    d,
                    d,
                    conv,
                    ref_start=d,
                    ref_end=date(2024, 8, 29),
                    frequency=Frequency.SEMI_ANNUAL,
                )
                == Decimal(0)
            )
        else:
            assert year_fraction(d, d, conv) == Decimal(0)

    with pytest.raises(ValueError, match="on or after start date"):
        year_fraction(date(2024, 3, 1), date(2024, 2, 29), DayCount.ACT_365F)


@given(
    start=st.dates(min_value=date(1990, 1, 1), max_value=date(2040, 12, 31)),
    delta_days=st.integers(min_value=0, max_value=4000),
)
@settings(max_examples=200)
def test_daycount_matches_quantlib_and_monotonic(start: date, delta_days: int) -> None:
    end = start + timedelta(days=delta_days)
    ql_start = _to_ql_date(start)
    ql_end = _to_ql_date(end)

    ql_map = [
        (DayCount.THIRTY_360_BOND, ql.Thirty360(ql.Thirty360.BondBasis)),
        (DayCount.THIRTY_E_360, ql.Thirty360(ql.Thirty360.EurobondBasis)),
        (DayCount.ACT_360, ql.Actual360()),
        (DayCount.ACT_365F, ql.Actual365Fixed()),
        (DayCount.ACT_ACT_ISDA, ql.ActualActual(ql.ActualActual.ISDA)),
    ]

    for conv, ql_dc in ql_map:
        yf = year_fraction(start, end, conv)
        assert yf >= Decimal(0)
        ql_yf = ql_dc.yearFraction(ql_start, ql_end)
        assert abs(float(yf) - ql_yf) < 1e-12, f"Mismatch for {conv} on {start}..{end}: {yf} vs {ql_yf}"

    # Additivity property for ACT/360, ACT/365F, ACT/ACT_ISDA across any midpoint
    if delta_days >= 2:
        mid = start + timedelta(days=delta_days // 2)
        for conv in (DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA):
            lhs = year_fraction(start, mid, conv) + year_fraction(mid, end, conv)
            rhs = year_fraction(start, end, conv)
            assert abs(lhs - rhs) <= Decimal("1e-26")
