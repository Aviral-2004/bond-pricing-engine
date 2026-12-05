"""Optional Phase 9 extensions: Callable/Puttable Yield-to-Worst and Floating-Rate Notes."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from enum import Enum
from typing import Sequence

from bondengine.curve import discount_factor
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
    ZeroCurve,
)
from bondengine.pricing import (
    OUTPUT_QUANTUM,
    PRECISION_DIGITS,
    price_from_yield,
    yield_from_price,
)
from bondengine.schedule import adjust_business_day, generate_schedule, period_year_fraction


class OptionType(str, Enum):
    """Embedded bond option type."""

    CALL = "call"
    PUT = "put"


@dataclass(frozen=True, slots=True)
class EmbeddedOptionEvent:
    """Single call or put exercise date with clean redemption price."""

    option_type: OptionType
    exercise_date: date
    exercise_price: Decimal


@dataclass(frozen=True, slots=True)
class WorkoutQuote:
    """Computed yield for a single workout horizon (maturity or option exercise date)."""

    workout_date: date
    workout_type: str
    redemption_price: Decimal
    yield_value: Decimal


@dataclass(frozen=True, slots=True)
class YieldToWorstResult:
    """Yield-to-maturity, yield-to-worst (callable), and yield-to-put summary."""

    bond_id: str
    settlement_date: date
    clean_price: Decimal
    dirty_price: Decimal
    ytm: Decimal
    yield_to_worst: Decimal
    worst_workout_date: date
    worst_workout_type: str
    yield_to_put: Decimal | None
    best_put_date: date | None
    workout_quotes: tuple[WorkoutQuote, ...]


def _truncated_workout_yield(
    spec: BondSpec,
    full_schedule: Schedule,
    *,
    clean_price: Decimal,
    exercise_date: date,
    exercise_price: Decimal,
) -> Decimal:
    """Compute yield to a call or put exercise_date with clean exercise_price."""
    if spec.bond_type == BondType.AMORTISING:
        raise ValueError("yield_to_worst currently supports bullet and zero_coupon bonds only")
    if exercise_date <= spec.settlement_date or exercise_date >= spec.maturity_date:
        raise ValueError(
            f"exercise_date ({exercise_date}) must be strictly between settlement_date "
            f"({spec.settlement_date}) and maturity_date ({spec.maturity_date})"
        )
    if not exercise_price.is_finite() or exercise_price <= Decimal(0):
        raise ValueError("exercise_price must be finite and strictly positive")

    # Build workout cash flows ending on exercise_date
    settle = spec.settlement_date
    total_periods = len(full_schedule.cash_flows)
    workout_cfs: list[CashFlow] = []

    for idx, cf in enumerate(full_schedule.cash_flows):
        if cf.accrual_end < exercise_date:
            workout_cfs.append(
                CashFlow(
                    payment_date=cf.payment_date,
                    accrual_start=cf.accrual_start,
                    accrual_end=cf.accrual_end,
                    coupon_amount=cf.coupon_amount,
                    principal_amount=Decimal(0),
                    remaining_principal=spec.face_value,
                )
            )
        elif cf.accrual_start < exercise_date <= cf.accrual_end:
            # Final period ends at exercise_date (regular if exercise_date == accrual_end, else stub)
            stub = StubType.NONE
            if idx == 0 and spec.stub_type in (StubType.SHORT_FRONT, StubType.LONG_FRONT):
                stub = spec.stub_type
            elif idx == total_periods - 1 and spec.stub_type in (StubType.SHORT_BACK, StubType.LONG_BACK):
                stub = spec.stub_type

            yf = period_year_fraction(
                cf.accrual_start,
                exercise_date,
                period_start=cf.accrual_start,
                period_end=cf.accrual_end,
                day_count=spec.day_count,
                frequency=spec.frequency,
                end_of_month=spec.end_of_month,
                stub_role=stub,
            )
            final_coupon = spec.face_value * spec.coupon_rate * yf
            pay_d = adjust_business_day(exercise_date, spec.business_day_convention, spec.calendar)
            workout_cfs.append(
                CashFlow(
                    payment_date=pay_d,
                    accrual_start=cf.accrual_start,
                    accrual_end=exercise_date,
                    coupon_amount=final_coupon,
                    principal_amount=exercise_price,
                    remaining_principal=spec.face_value,
                )
            )
            break

    # Adjust original accrued interest on settlement_date using the full schedule,
    # and pass a matching truncated BondSpec + workout Schedule to yield_from_price.
    workout_spec = replace(spec, maturity_date=exercise_date, face_value=exercise_price)
    workout_sch = Schedule(
        cash_flows=tuple(workout_cfs),
        day_count=full_schedule.day_count,
        frequency=full_schedule.frequency,
    )
    # Use dirty_price computed from full bond's accrued interest so settlement cash matches market quote
    full_accrued = price_from_yield(spec, Decimal("0"), schedule=full_schedule).accrued_interest
    target_dirty = clean_price + full_accrued
    solved = yield_from_price(workout_spec, target_dirty, is_clean=False, schedule=workout_sch)
    return solved.ytm


def yield_to_worst(
    spec: BondSpec,
    clean_price: Decimal,
    options: Sequence[EmbeddedOptionEvent],
) -> YieldToWorstResult:
    """Compute YTM, Yield-to-Worst (min across YTM and call yields), and Yield-to-Put."""
    full_sch = generate_schedule(spec)
    ytm_res = yield_from_price(spec, clean_price, is_clean=True, schedule=full_sch)

    quotes: list[WorkoutQuote] = [
        WorkoutQuote(
            workout_date=spec.maturity_date,
            workout_type="maturity",
            redemption_price=spec.face_value,
            yield_value=ytm_res.ytm,
        )
    ]

    call_quotes: list[WorkoutQuote] = [quotes[0]]
    put_quotes: list[WorkoutQuote] = []

    for opt in options:
        if opt.exercise_date <= spec.settlement_date or opt.exercise_date >= spec.maturity_date:
            continue
        y_opt = _truncated_workout_yield(
            spec,
            full_sch,
            clean_price=clean_price,
            exercise_date=opt.exercise_date,
            exercise_price=opt.exercise_price,
        )
        wq = WorkoutQuote(
            workout_date=opt.exercise_date,
            workout_type=opt.option_type.value,
            redemption_price=opt.exercise_price,
            yield_value=y_opt,
        )
        quotes.append(wq)
        if opt.option_type == OptionType.CALL:
            call_quotes.append(wq)
        else:
            put_quotes.append(wq)

    worst_call = min(call_quotes, key=lambda q: q.yield_value)
    best_put = max([quotes[0], *put_quotes], key=lambda q: q.yield_value) if put_quotes else None

    return YieldToWorstResult(
        bond_id=spec.bond_id,
        settlement_date=spec.settlement_date,
        clean_price=ytm_res.clean_price,
        dirty_price=ytm_res.dirty_price,
        ytm=ytm_res.ytm,
        yield_to_worst=worst_call.yield_value,
        worst_workout_date=worst_call.workout_date,
        worst_workout_type=worst_call.workout_type,
        yield_to_put=best_put.yield_value if best_put is not None else None,
        best_put_date=best_put.workout_date if best_put is not None else None,
        workout_quotes=tuple(quotes),
    )


@dataclass(frozen=True, slots=True)
class FRNSpec:
    """Specification for a Floating-Rate Note (FRN)."""

    bond_id: str
    currency: str
    face_value: Decimal
    issue_date: date
    maturity_date: date
    settlement_date: date
    frequency: Frequency
    day_count: DayCount
    business_day_convention: BusinessDayConvention
    quoted_margin: Decimal
    current_index_fixing: Decimal
    floor_rate: Decimal | None = None
    cap_rate: Decimal | None = None
    end_of_month: bool = False
    calendar: HolidayCalendar = field(default_factory=HolidayCalendar)


@dataclass(frozen=True, slots=True)
class FRNPricingResult:
    """Valuation result for a Floating-Rate Note."""

    bond_id: str
    currency: str
    settlement_date: date
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    discount_margin: Decimal
    cash_flows: tuple[CashFlow, ...]


def _clip_rate(rate: Decimal, floor_rate: Decimal | None, cap_rate: Decimal | None) -> Decimal:
    out = rate
    if floor_rate is not None and out < floor_rate:
        out = floor_rate
    if cap_rate is not None and out > cap_rate:
        out = cap_rate
    return out


def _build_frn_cash_flows(spec: FRNSpec, curve: ZeroCurve) -> tuple[list[CashFlow], Decimal]:
    """Project FRN cash flows using current fixing + forward rates from ZeroCurve."""
    if spec.frequency.periods_per_year <= 0:
        raise ValueError("FRN frequency must be positive")
    if spec.settlement_date < spec.issue_date or spec.settlement_date >= spec.maturity_date:
        raise ValueError("settlement_date must satisfy issue_date <= settlement_date < maturity_date")
    if spec.floor_rate is not None and spec.cap_rate is not None and spec.floor_rate > spec.cap_rate:
        raise ValueError("floor_rate must not exceed cap_rate")

    # Reuse BondSpec schedule generator for exact date grid & BDA handling
    dummy_spec = BondSpec(
        bond_id=spec.bond_id,
        currency=spec.currency,
        face_value=spec.face_value,
        issue_date=spec.issue_date,
        maturity_date=spec.maturity_date,
        settlement_date=spec.settlement_date,
        dated_date=spec.issue_date,
        coupon_rate=Decimal(0),
        frequency=spec.frequency,
        day_count=spec.day_count,
        business_day_convention=spec.business_day_convention,
        bond_type=BondType.BULLET,
        end_of_month=spec.end_of_month,
        calendar=spec.calendar,
    )
    base_sch = generate_schedule(dummy_spec)
    settle = spec.settlement_date
    dc = DayCount.ACT_365F if spec.day_count == DayCount.ACT_ACT_ICMA else spec.day_count

    remaining_base = [cf for cf in base_sch.cash_flows if cf.payment_date > settle]
    if not remaining_base:
        raise ValueError("FRN has no remaining cash flows after settlement_date")

    projected: list[CashFlow] = []
    accrued = Decimal(0)

    for idx, cf in enumerate(remaining_base):
        alpha = period_year_fraction(
            cf.accrual_start,
            cf.accrual_end,
            period_start=cf.accrual_start,
            period_end=cf.accrual_end,
            day_count=spec.day_count,
            frequency=spec.frequency,
            end_of_month=spec.end_of_month,
        )
        if idx == 0:
            coupon_rate = _clip_rate(
                spec.current_index_fixing + spec.quoted_margin,
                spec.floor_rate,
                spec.cap_rate,
            )
            if settle > cf.accrual_start:
                acc_yf = period_year_fraction(
                    cf.accrual_start,
                    min(settle, cf.accrual_end),
                    period_start=cf.accrual_start,
                    period_end=cf.accrual_end,
                    day_count=spec.day_count,
                    frequency=spec.frequency,
                    end_of_month=spec.end_of_month,
                )
                accrued = spec.face_value * coupon_rate * acc_yf
        else:
            t_start = year_fraction(settle, cf.accrual_start, dc)
            t_end = year_fraction(settle, cf.payment_date, dc)
            prev_pay = remaining_base[idx - 1].payment_date
            t_prev = year_fraction(settle, prev_pay, dc)
            df_start = discount_factor(curve, t_prev)
            df_end = discount_factor(curve, t_end)
            dt_fwd = t_end - t_prev
            fwd_rate = ((df_start / df_end) - Decimal(1)) / dt_fwd
            # Scale coupon over accrual interval matching discounting interval when regular
            coupon_rate = _clip_rate(fwd_rate + spec.quoted_margin, spec.floor_rate, spec.cap_rate)
            alpha = dt_fwd

        coupon_amt = spec.face_value * coupon_rate * alpha
        projected.append(
            CashFlow(
                payment_date=cf.payment_date,
                accrual_start=cf.accrual_start,
                accrual_end=cf.accrual_end,
                coupon_amount=coupon_amt,
                principal_amount=cf.principal_amount,
                remaining_principal=spec.face_value,
            )
        )

    return projected, accrued


def price_frn(
    spec: FRNSpec,
    curve: ZeroCurve,
    *,
    discount_margin: Decimal = Decimal(0),
) -> FRNPricingResult:
    """Price a Floating-Rate Note off a bootstrapped ZeroCurve and discount margin."""
    if not discount_margin.is_finite():
        raise ValueError("discount_margin must be finite")

    with localcontext() as ctx:
        ctx.prec = PRECISION_DIGITS
        ctx.rounding = ROUND_HALF_EVEN

        cfs, accrued_raw = _build_frn_cash_flows(spec, curve)
        dc = DayCount.ACT_365F if spec.day_count == DayCount.ACT_ACT_ICMA else spec.day_count
        k_dec = Decimal(spec.frequency.periods_per_year)

        dirty_raw = Decimal(0)
        for cf in cfs:
            t = year_fraction(spec.settlement_date, cf.payment_date, dc)
            df_base = discount_factor(curve, t)
            if discount_margin == Decimal(0):
                df = df_base
            else:
                r_k = k_dec * (df_base ** (Decimal(-1) / (k_dec * t)) - Decimal(1))
                one_plus = Decimal(1) + (r_k + discount_margin) / k_dec
                if one_plus <= Decimal(0):
                    raise ValueError("Zero rate + discount_margin violates periodic domain")
                df = one_plus ** (-k_dec * t)
            dirty_raw += cf.total_amount * df

        clean_raw = dirty_raw - accrued_raw
        accrued = accrued_raw.quantize(OUTPUT_QUANTUM, rounding=ROUND_HALF_EVEN)
        clean = clean_raw.quantize(OUTPUT_QUANTUM, rounding=ROUND_HALF_EVEN)
        dirty = clean + accrued

        return FRNPricingResult(
            bond_id=spec.bond_id,
            currency=spec.currency,
            settlement_date=spec.settlement_date,
            clean_price=clean,
            dirty_price=dirty,
            accrued_interest=accrued,
            discount_margin=discount_margin.quantize(OUTPUT_QUANTUM, rounding=ROUND_HALF_EVEN),
            cash_flows=tuple(cfs),
        )


def discount_margin_from_price(
    spec: FRNSpec,
    curve: ZeroCurve,
    clean_price: Decimal,
    *,
    tolerance: Decimal = Decimal("1e-18"),
    max_iterations: int = 80,
) -> FRNPricingResult:
    """Solve FRN discount margin from clean price via bracketed bisection/Newton."""
    if not clean_price.is_finite() or clean_price <= Decimal(0):
        raise ValueError("clean_price must be finite and strictly positive")

    with localcontext() as ctx:
        ctx.prec = PRECISION_DIGITS
        ctx.rounding = ROUND_HALF_EVEN

        lo = Decimal("-0.50")
        hi = Decimal("1.00")
        while price_frn(spec, curve, discount_margin=lo).clean_price < clean_price:
            lo = (lo - Decimal("0.50")) / Decimal(2)
            if lo < Decimal("-0.99"):
                raise ValueError("Clean price is above maximum achievable FRN price")
        while price_frn(spec, curve, discount_margin=hi).clean_price > clean_price:
            hi *= Decimal(2)
            if hi > Decimal("100"):
                raise ValueError("Clean price is too low to solve discount margin <= 100")

        price_tol = tolerance * spec.face_value
        mid = Decimal(0)
        for _ in range(max_iterations):
            mid = (lo + hi) / Decimal(2)
            res = price_frn(spec, curve, discount_margin=mid)
            diff = res.clean_price - clean_price
            if abs(diff) <= price_tol or abs(hi - lo) <= Decimal("1e-20"):
                return res
            if diff > Decimal(0):
                lo = mid
            else:
                hi = mid

        return price_frn(spec, curve, discount_margin=mid)
