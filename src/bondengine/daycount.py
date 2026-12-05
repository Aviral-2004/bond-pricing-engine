"""Deterministic day-count convention calculations using Decimal arithmetic."""

from __future__ import annotations

import calendar
from datetime import date
from decimal import Decimal

from bondengine.domain import DayCount, Frequency

_D360 = Decimal(360)
_D365 = Decimal(365)
_D366 = Decimal(366)


def _days_in_year(year: int) -> Decimal:
    return _D366 if calendar.isleap(year) else _D365


def _thirty_360_days(start: date, end: date, *, eurobond: bool) -> int:
    d1 = 30 if start.day == 31 else start.day
    if eurobond:
        d2 = 30 if end.day == 31 else end.day
    else:
        d2 = 30 if (end.day == 31 and d1 == 30) else end.day
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def day_count_numerator(start: date, end: date, convention: DayCount) -> int:
    """Return the integer day-count numerator between start and end (end >= start)."""
    if end < start:
        raise ValueError(f"end date ({end}) must be on or after start date ({start})")
    if start == end:
        return 0
    if convention == DayCount.THIRTY_360_BOND:
        return _thirty_360_days(start, end, eurobond=False)
    if convention == DayCount.THIRTY_E_360:
        return _thirty_360_days(start, end, eurobond=True)
    return (end - start).days


def year_fraction(
    start: date,
    end: date,
    convention: DayCount,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: Frequency | None = None,
) -> Decimal:
    """Compute the year fraction between start and end under the given DayCount."""
    if end < start:
        raise ValueError(f"end date ({end}) must be on or after start date ({start})")
    if start == end:
        return Decimal(0)

    if convention == DayCount.THIRTY_360_BOND:
        return Decimal(_thirty_360_days(start, end, eurobond=False)) / _D360

    if convention == DayCount.THIRTY_E_360:
        return Decimal(_thirty_360_days(start, end, eurobond=True)) / _D360

    if convention == DayCount.ACT_360:
        return Decimal((end - start).days) / _D360

    if convention == DayCount.ACT_365F:
        return Decimal((end - start).days) / _D365

    if convention == DayCount.ACT_ACT_ISDA:
        if start.year == end.year:
            return Decimal((end - start).days) / _days_in_year(start.year)

        total = Decimal(0)
        first_year_end = date(start.year + 1, 1, 1)
        total += Decimal((first_year_end - start).days) / _days_in_year(start.year)

        for year in range(start.year + 1, end.year):
            total += Decimal(1)

        last_year_start = date(end.year, 1, 1)
        if end > last_year_start:
            total += Decimal((end - last_year_start).days) / _days_in_year(end.year)
        return total

    if convention == DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or frequency is None:
            raise ValueError(
                "ACT/ACT_ICMA requires explicit ref_start, ref_end, and non-zero frequency"
            )
        if frequency.periods_per_year <= 0:
            raise ValueError("ACT/ACT_ICMA requires a positive coupon frequency")
        if ref_end <= ref_start:
            raise ValueError(f"ref_end ({ref_end}) must be strictly after ref_start ({ref_start})")
        actual_days = (end - start).days
        ref_days = (ref_end - ref_start).days
        return Decimal(actual_days) / Decimal(frequency.periods_per_year * ref_days)

    raise ValueError(f"Unsupported day-count convention: {convention}")
