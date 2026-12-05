"""Cash-flow schedule generation, business-day adjustments, EOM rolling, and stubs."""

from __future__ import annotations

import calendar as std_calendar
from datetime import date, timedelta
from decimal import Decimal

from bondengine.daycount import year_fraction
from bondengine.domain import (
    BondSpec,
    BondType,
    BusinessDayConvention,
    CashFlow,
    DayCount,
    Frequency,
    HolidayCalendar,
    Schedule,
    StubType,
)


def is_end_of_month(d: date) -> bool:
    """Return True if d is the last calendar day of its month."""
    return d.day == std_calendar.monthrange(d.year, d.month)[1]


def add_months(
    d: date,
    months: int,
    *,
    end_of_month: bool = False,
    anchor_is_eom: bool | None = None,
) -> date:
    """Shift date by a signed number of months with optional end-of-month preservation."""
    total_months = d.year * 12 + (d.month - 1) + months
    target_year, target_month_zero = divmod(total_months, 12)
    target_month = target_month_zero + 1
    last_day = std_calendar.monthrange(target_year, target_month)[1]

    use_eom = end_of_month and (anchor_is_eom if anchor_is_eom is not None else is_end_of_month(d))
    target_day = last_day if use_eom else min(d.day, last_day)
    return date(target_year, target_month, target_day)


def adjust_business_day(
    d: date,
    convention: BusinessDayConvention,
    calendar: HolidayCalendar,
) -> date:
    """Adjust a date to a business day according to the given convention and calendar."""
    if convention == BusinessDayConvention.UNADJUSTED or calendar.is_business_day(d):
        return d

    if convention == BusinessDayConvention.FOLLOWING:
        return _step_to_business_day(d, step=1, calendar=calendar)

    if convention == BusinessDayConvention.PRECEDING:
        return _step_to_business_day(d, step=-1, calendar=calendar)

    if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
        candidate = _step_to_business_day(d, step=1, calendar=calendar)
        if candidate.month != d.month:
            return _step_to_business_day(d, step=-1, calendar=calendar)
        return candidate

    raise ValueError(f"Unsupported business day convention: {convention}")


def _step_to_business_day(d: date, *, step: int, calendar: HolidayCalendar) -> date:
    delta = timedelta(days=step)
    cur = d
    for _ in range(366):
        if calendar.is_business_day(cur):
            return cur
        cur += delta
    raise ValueError(f"No business day found within 366 days of {d}")


def period_year_fraction(
    sub_start: date,
    sub_end: date,
    *,
    period_start: date,
    period_end: date,
    day_count: DayCount,
    frequency: Frequency,
    end_of_month: bool = False,
    stub_role: StubType = StubType.NONE,
) -> Decimal:
    """Compute day-count fraction for [sub_start, sub_end] inside a coupon period.

    Handles ACT/ACT_ICMA regular periods as well as short/long front and back stubs
    using ICMA Rule 251 notional reference periods.
    """
    if sub_end < sub_start:
        raise ValueError(f"sub_end ({sub_end}) must be on or after sub_start ({sub_start})")
    if sub_start == sub_end:
        return Decimal(0)

    if day_count != DayCount.ACT_ACT_ICMA:
        return year_fraction(sub_start, sub_end, day_count)

    if frequency.periods_per_year <= 0:
        raise ValueError("ACT/ACT_ICMA requires a positive coupon frequency")

    if stub_role == StubType.NONE:
        return year_fraction(
            sub_start,
            sub_end,
            day_count,
            ref_start=period_start,
            ref_end=period_end,
            frequency=frequency,
        )

    months = frequency.months_per_period

    if stub_role in (StubType.SHORT_FRONT, StubType.LONG_FRONT):
        anchor_eom = end_of_month and is_end_of_month(period_end)
        refs = [period_end]
        idx = 1
        while refs[-1] > period_start:
            refs.append(add_months(period_end, -idx * months, end_of_month=end_of_month, anchor_is_eom=anchor_eom))
            idx += 1
        refs.reverse()  # ascending notional dates covering [period_start, period_end]
    elif stub_role in (StubType.SHORT_BACK, StubType.LONG_BACK):
        anchor_eom = end_of_month and is_end_of_month(period_start)
        refs = [period_start]
        idx = 1
        while refs[-1] < period_end:
            refs.append(add_months(period_start, idx * months, end_of_month=end_of_month, anchor_is_eom=anchor_eom))
            idx += 1
    else:
        raise ValueError(f"Unsupported stub_role: {stub_role}")

    total = Decimal(0)
    for r_start, r_end in zip(refs[:-1], refs[1:]):
        overlap_start = max(sub_start, r_start)
        overlap_end = min(sub_end, r_end)
        if overlap_end > overlap_start:
            total += year_fraction(
                overlap_start,
                overlap_end,
                DayCount.ACT_ACT_ICMA,
                ref_start=r_start,
                ref_end=r_end,
                frequency=frequency,
            )
    return total


def _generate_unadjusted_dates(spec: BondSpec) -> list[date]:
    if spec.bond_type == BondType.ZERO_COUPON:
        return [spec.dated_date, spec.maturity_date]

    months = spec.frequency.months_per_period
    if months <= 0:
        raise ValueError(f"Coupon bond requires positive frequency, got {spec.frequency.value}")

    if spec.stub_type == StubType.NONE:
        anchor_eom = spec.end_of_month and is_end_of_month(spec.maturity_date)
        dates = [spec.maturity_date]
        step = 1
        while dates[-1] > spec.dated_date:
            prev_d = add_months(
                spec.maturity_date,
                -step * months,
                end_of_month=spec.end_of_month,
                anchor_is_eom=anchor_eom,
            )
            dates.append(prev_d)
            step += 1
        if dates[-1] != spec.dated_date:
            raise ValueError(
                f"Schedule from dated_date ({spec.dated_date}) to maturity_date ({spec.maturity_date}) "
                f"is irregular for {spec.frequency.value} frequency; specify stub_type and stub anchor date"
            )
        dates.reverse()
        return dates

    if spec.stub_type in (StubType.SHORT_FRONT, StubType.LONG_FRONT):
        assert spec.first_coupon_date is not None
        anchor_eom = spec.end_of_month and is_end_of_month(spec.maturity_date)
        dates = [spec.maturity_date]
        step = 1
        while dates[-1] > spec.first_coupon_date:
            prev_d = add_months(
                spec.maturity_date,
                -step * months,
                end_of_month=spec.end_of_month,
                anchor_is_eom=anchor_eom,
            )
            dates.append(prev_d)
            step += 1
        if dates[-1] != spec.first_coupon_date:
            raise ValueError(
                f"first_coupon_date ({spec.first_coupon_date}) does not align with {spec.frequency.value} "
                f"backward schedule from maturity_date ({spec.maturity_date})"
            )

        regular_prev = add_months(
            spec.first_coupon_date,
            -months,
            end_of_month=spec.end_of_month,
            anchor_is_eom=anchor_eom,
        )
        if spec.stub_type == StubType.SHORT_FRONT and not (spec.dated_date > regular_prev):
            raise ValueError(
                f"dated_date ({spec.dated_date}) to first_coupon_date ({spec.first_coupon_date}) "
                f"is not shorter than one regular period (expected dated_date > {regular_prev})"
            )
        if spec.stub_type == StubType.LONG_FRONT and not (spec.dated_date < regular_prev):
            raise ValueError(
                f"dated_date ({spec.dated_date}) to first_coupon_date ({spec.first_coupon_date}) "
                f"is not longer than one regular period (expected dated_date < {regular_prev})"
            )

        dates.append(spec.dated_date)
        dates.reverse()
        return dates

    if spec.stub_type in (StubType.SHORT_BACK, StubType.LONG_BACK):
        assert spec.penultimate_coupon_date is not None
        anchor_eom = spec.end_of_month and is_end_of_month(spec.dated_date)
        dates = [spec.dated_date]
        step = 1
        while dates[-1] < spec.penultimate_coupon_date:
            next_d = add_months(
                spec.dated_date,
                step * months,
                end_of_month=spec.end_of_month,
                anchor_is_eom=anchor_eom,
            )
            dates.append(next_d)
            step += 1
        if dates[-1] != spec.penultimate_coupon_date:
            raise ValueError(
                f"penultimate_coupon_date ({spec.penultimate_coupon_date}) does not align with {spec.frequency.value} "
                f"forward schedule from dated_date ({spec.dated_date})"
            )

        regular_next = add_months(
            spec.penultimate_coupon_date,
            months,
            end_of_month=spec.end_of_month,
            anchor_is_eom=anchor_eom,
        )
        if spec.stub_type == StubType.SHORT_BACK and not (spec.maturity_date < regular_next):
            raise ValueError(
                f"penultimate_coupon_date ({spec.penultimate_coupon_date}) to maturity_date ({spec.maturity_date}) "
                f"is not shorter than one regular period (expected maturity_date < {regular_next})"
            )
        if spec.stub_type == StubType.LONG_BACK and not (spec.maturity_date > regular_next):
            raise ValueError(
                f"penultimate_coupon_date ({spec.penultimate_coupon_date}) to maturity_date ({spec.maturity_date}) "
                f"is not longer than one regular period (expected maturity_date > {regular_next})"
            )

        dates.append(spec.maturity_date)
        return dates

    raise ValueError(f"Unsupported stub_type: {spec.stub_type}")


def generate_schedule(spec: BondSpec) -> Schedule:
    """Generate the complete cash-flow schedule for a validated BondSpec."""
    unadjusted = _generate_unadjusted_dates(spec)

    if spec.bond_type == BondType.ZERO_COUPON:
        pay_date = adjust_business_day(spec.maturity_date, spec.business_day_convention, spec.calendar)
        cf = CashFlow(
            payment_date=pay_date,
            accrual_start=spec.dated_date,
            accrual_end=spec.maturity_date,
            coupon_amount=Decimal(0),
            principal_amount=spec.face_value,
            remaining_principal=spec.face_value,
        )
        return Schedule(cash_flows=(cf,), day_count=spec.day_count, frequency=spec.frequency)

    num_periods = len(unadjusted) - 1
    payment_dates = [
        adjust_business_day(d, spec.business_day_convention, spec.calendar) for d in unadjusted[1:]
    ]

    # Map principal repayments onto schedule periods
    principal_by_period: list[Decimal] = [Decimal(0)] * num_periods
    if spec.bond_type == BondType.BULLET:
        principal_by_period[-1] = spec.face_value
    elif spec.bond_type == BondType.AMORTISING:
        unadj_to_idx = {d: idx for idx, d in enumerate(unadjusted[1:])}
        pay_to_idx = {d: idx for idx, d in enumerate(payment_dates)}
        for entry in spec.amortisation_schedule:
            idx = unadj_to_idx.get(entry.payment_date)
            if idx is None:
                idx = pay_to_idx.get(entry.payment_date)
            if idx is None:
                raise ValueError(
                    f"Amortisation date {entry.payment_date} does not match any scheduled coupon date"
                )
            principal_by_period[idx] += entry.principal
    else:
        raise ValueError(f"Unsupported bond_type: {spec.bond_type}")

    cash_flows: list[CashFlow] = []
    remaining = spec.face_value
    for idx in range(num_periods):
        acc_start = unadjusted[idx]
        acc_end = unadjusted[idx + 1]
        pay_date = payment_dates[idx]

        stub_role = StubType.NONE
        if idx == 0 and spec.stub_type in (StubType.SHORT_FRONT, StubType.LONG_FRONT):
            stub_role = spec.stub_type
        elif idx == num_periods - 1 and spec.stub_type in (StubType.SHORT_BACK, StubType.LONG_BACK):
            stub_role = spec.stub_type

        yf = period_year_fraction(
            acc_start,
            acc_end,
            period_start=acc_start,
            period_end=acc_end,
            day_count=spec.day_count,
            frequency=spec.frequency,
            end_of_month=spec.end_of_month,
            stub_role=stub_role,
        )
        coupon = remaining * spec.coupon_rate * yf
        principal = principal_by_period[idx]

        cash_flows.append(
            CashFlow(
                payment_date=pay_date,
                accrual_start=acc_start,
                accrual_end=acc_end,
                coupon_amount=coupon,
                principal_amount=principal,
                remaining_principal=remaining,
            )
        )
        remaining -= principal

    if remaining != Decimal(0):
        raise ValueError(f"Principal conservation invariant violated: remaining={remaining}")

    return Schedule(cash_flows=tuple(cash_flows), day_count=spec.day_count, frequency=spec.frequency)
