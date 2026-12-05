"""Decimal reference bond pricer, yield solver, and analytical risk measures.

Compounding & Rounding Rules:
- Arithmetic runs inside a local Decimal context with `prec = 34` and `ROUND_HALF_EVEN`.
- Discounting uses periodic compounding at `k = spec.effective_compounding_frequency.periods_per_year`:
    DF(t) = (1 + y / k) ** (-k * t)
  where `t` is the day-count year fraction from `settlement_date` to cash-flow `payment_date`
  (or stepped ICMA Rule 251 period fractions when `day_count == ACT/ACT_ICMA`).
- `PricingResult` preserves full internal precision so `dirty_price == clean_price + accrued_interest`
  and price->yield->price round-trips hold without intermediate rounding drift. Call
  `round_display(value, places=6)` for display-level `ROUND_HALF_EVEN` quantization.
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_EVEN, localcontext

from bondengine.daycount import year_fraction
from bondengine.domain import (
    BondSpec,
    BondType,
    CashFlow,
    DayCount,
    PricingResult,
    Schedule,
    StubType,
)
from bondengine.schedule import generate_schedule, period_year_fraction

PRECISION_DIGITS = 34
OUTPUT_QUANTUM = Decimal("1e-15")
COMPOUNDING_RULE_DESC = "periodic: DF(t) = (1 + y / k)^(-k * t)"
ROUNDING_RULE_DESC = "internal: 34-digit Decimal; output: 1e-15 ROUND_HALF_EVEN (dirty = clean + accrued)"


def round_display(value: Decimal, places: int = 6) -> Decimal:
    """Quantize a Decimal value using ROUND_HALF_EVEN to the requested decimal places."""
    if places < 0:
        raise ValueError("places must be >= 0")
    quantum = Decimal(1).scaleb(-places)
    return value.quantize(quantum, rounding=ROUND_HALF_EVEN)


def _stub_role_for_index(idx: int, total_periods: int, spec: BondSpec) -> StubType:
    if idx == 0 and spec.stub_type in (StubType.SHORT_FRONT, StubType.LONG_FRONT):
        return spec.stub_type
    if idx == total_periods - 1 and spec.stub_type in (StubType.SHORT_BACK, StubType.LONG_BACK):
        return spec.stub_type
    return StubType.NONE


def _remaining_cash_flows(
    spec: BondSpec,
    schedule: Schedule,
) -> list[tuple[int, CashFlow, bool]]:
    """Return remaining cash flows after settlement_date with ex-dividend coupon eligibility.

    Each tuple is (schedule_index, cash_flow, include_coupon).
    """
    settle = spec.settlement_date
    remaining: list[tuple[int, CashFlow, bool]] = []
    for idx, cf in enumerate(schedule.cash_flows):
        if cf.payment_date <= settle:
            continue
        include_coupon = True
        if spec.ex_dividend_days > 0:
            ex_div_date = cf.payment_date - timedelta(days=spec.ex_dividend_days)
            if settle >= ex_div_date:
                include_coupon = False
        if include_coupon or cf.principal_amount > Decimal(0):
            remaining.append((idx, cf, include_coupon))
    return remaining


def _time_to_cash_flows(
    spec: BondSpec,
    schedule: Schedule,
    remaining: list[tuple[int, CashFlow, bool]],
) -> list[tuple[Decimal, Decimal]]:
    """Return [(time_in_years, effective_amount), ...] from settlement_date."""
    settle = spec.settlement_date
    total_periods = len(schedule.cash_flows)
    items: list[tuple[Decimal, Decimal]] = []

    if spec.day_count != DayCount.ACT_ACT_ICMA or spec.bond_type == BondType.ZERO_COUPON:
        dc = DayCount.ACT_365F if (spec.day_count == DayCount.ACT_ACT_ICMA and spec.bond_type == BondType.ZERO_COUPON) else spec.day_count
        t_accum = Decimal(0)
        prev_date: date | None = None
        for pos, (_, cf, include_coupon) in enumerate(remaining):
            amt = (cf.coupon_amount if include_coupon else Decimal(0)) + cf.principal_amount
            if pos == 0:
                if settle >= cf.accrual_start and cf.payment_date >= cf.accrual_start:
                    t_accum = year_fraction(cf.accrual_start, cf.payment_date, dc) - year_fraction(
                        cf.accrual_start, settle, dc
                    )
                else:
                    t_accum = year_fraction(settle, cf.payment_date, dc)
            else:
                assert prev_date is not None
                t_accum += year_fraction(prev_date, cf.payment_date, dc)
            prev_date = cf.payment_date
            items.append((t_accum, amt))
        return items

    # ACT/ACT_ICMA stepped period fractions across actual payment_dates
    # using each period's unadjusted [accrual_start, accrual_end] as ICMA reference.
    t_accum = Decimal(0)
    prev_date = settle
    for idx, cf, include_coupon in remaining:
        stub = _stub_role_for_index(idx, total_periods, spec)
        if stub == StubType.NONE:
            step = year_fraction(
                prev_date,
                cf.payment_date,
                DayCount.ACT_ACT_ICMA,
                ref_start=cf.accrual_start,
                ref_end=cf.accrual_end,
                frequency=spec.frequency,
            )
        else:
            # Split across notional stub periods up to accrual_end, plus any BDA day delta
            capped_start = min(prev_date, cf.accrual_end)
            capped_end = min(cf.payment_date, cf.accrual_end)
            step = period_year_fraction(
                capped_start,
                capped_end,
                period_start=cf.accrual_start,
                period_end=cf.accrual_end,
                day_count=spec.day_count,
                frequency=spec.frequency,
                end_of_month=spec.end_of_month,
                stub_role=stub,
            )
            bda_delta = (cf.payment_date - cf.accrual_end).days - max(0, (prev_date - cf.accrual_end).days)
            if bda_delta != 0:
                ref_days = Decimal((cf.accrual_end - cf.accrual_start).days)
                step += Decimal(bda_delta) / (Decimal(spec.frequency.periods_per_year) * ref_days)
        t_accum += step
        prev_date = cf.payment_date
        amt = (cf.coupon_amount if include_coupon else Decimal(0)) + cf.principal_amount
        items.append((t_accum, amt))

    return items


def accrued_interest(spec: BondSpec, schedule: Schedule | None = None) -> Decimal:
    """Compute accrued interest on spec.settlement_date."""
    if spec.bond_type == BondType.ZERO_COUPON or spec.coupon_rate == Decimal(0):
        return Decimal(0)

    sch = schedule if schedule is not None else generate_schedule(spec)
    settle = spec.settlement_date
    total_periods = len(sch.cash_flows)

    with localcontext() as ctx:
        ctx.prec = PRECISION_DIGITS
        ctx.rounding = ROUND_HALF_EVEN

        for idx, cf in enumerate(sch.cash_flows):
            if cf.payment_date <= settle:
                continue
            stub = _stub_role_for_index(idx, total_periods, spec)

            if spec.ex_dividend_days > 0:
                ex_div_date = cf.payment_date - timedelta(days=spec.ex_dividend_days)
                if settle >= ex_div_date:
                    # Ex-dividend: negative accrued interest from settlement to accrual_end
                    if settle >= cf.accrual_end:
                        return Decimal(0)
                    rem_yf = period_year_fraction(
                        settle,
                        cf.accrual_end,
                        period_start=cf.accrual_start,
                        period_end=cf.accrual_end,
                        day_count=spec.day_count,
                        frequency=spec.frequency,
                        end_of_month=spec.end_of_month,
                        stub_role=stub,
                    )
                    return -(cf.remaining_principal * spec.coupon_rate * rem_yf)

            if settle <= cf.accrual_start:
                return Decimal(0)

            acc_end = min(settle, cf.accrual_end)
            acc_yf = period_year_fraction(
                cf.accrual_start,
                acc_end,
                period_start=cf.accrual_start,
                period_end=cf.accrual_end,
                day_count=spec.day_count,
                frequency=spec.frequency,
                end_of_month=spec.end_of_month,
                stub_role=stub,
            )
            return cf.remaining_principal * spec.coupon_rate * acc_yf

    return Decimal(0)


def _evaluate_price_and_derivatives(
    cf_terms: list[tuple[Decimal, Decimal]],
    ytm: Decimal,
    k: int,
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Return (dirty_price, dP_dy, d2P_dy2, sum_t_pv) at yield ytm."""
    k_dec = Decimal(k)
    one_plus = Decimal(1) + ytm / k_dec
    if one_plus <= Decimal(0):
        raise ValueError(f"Yield {ytm} violates periodic compounding domain (1 + y/{k} <= 0)")

    inv_one_plus = Decimal(1) / one_plus
    inv_k = Decimal(1) / k_dec

    dirty = Decimal(0)
    sum_t_pv = Decimal(0)
    sum_t_t_plus_inv_k_pv = Decimal(0)

    for t, amt in cf_terms:
        if amt == Decimal(0):
            continue
        df = one_plus ** (-k_dec * t)
        pv = amt * df
        dirty += pv
        sum_t_pv += t * pv
        sum_t_t_plus_inv_k_pv += t * (t + inv_k) * pv

    dp_dy = -sum_t_pv * inv_one_plus
    d2p_dy2 = sum_t_t_plus_inv_k_pv * (inv_one_plus * inv_one_plus)
    return dirty, dp_dy, d2p_dy2, sum_t_pv


def price_from_yield(
    spec: BondSpec,
    ytm: Decimal,
    schedule: Schedule | None = None,
) -> PricingResult:
    """Price a bond and compute risk measures from an annualised yield-to-maturity."""
    sch = schedule if schedule is not None else generate_schedule(spec)
    remaining = _remaining_cash_flows(spec, sch)
    if not remaining:
        raise ValueError(f"No remaining cash flows after settlement_date {spec.settlement_date}")

    comp_freq = spec.effective_compounding_frequency
    k = comp_freq.periods_per_year
    if k <= 0:
        raise ValueError(f"Compounding frequency must be positive, got {comp_freq.value}")

    with localcontext() as ctx:
        ctx.prec = PRECISION_DIGITS
        ctx.rounding = ROUND_HALF_EVEN

        cf_terms = _time_to_cash_flows(spec, sch, remaining)
        accrued_raw = accrued_interest(spec, sch)
        dirty_raw, dp_dy, d2p_dy2, sum_t_pv = _evaluate_price_and_derivatives(cf_terms, ytm, k)
        clean_raw = dirty_raw - accrued_raw

        macaulay = (sum_t_pv / dirty_raw).quantize(OUTPUT_QUANTUM, rounding=ROUND_HALF_EVEN)
        modified = (-dp_dy / dirty_raw).quantize(OUTPUT_QUANTUM, rounding=ROUND_HALF_EVEN)
        convexity = (d2p_dy2 / dirty_raw).quantize(OUTPUT_QUANTUM, rounding=ROUND_HALF_EVEN)
        dv01 = (modified * dirty_raw * Decimal("0.0001")).quantize(OUTPUT_QUANTUM, rounding=ROUND_HALF_EVEN)

        accrued = accrued_raw.quantize(OUTPUT_QUANTUM, rounding=ROUND_HALF_EVEN)
        clean = clean_raw.quantize(OUTPUT_QUANTUM, rounding=ROUND_HALF_EVEN)
        dirty = clean + accrued

        return PricingResult(
            bond_id=spec.bond_id,
            currency=spec.currency,
            settlement_date=spec.settlement_date,
            clean_price=clean,
            dirty_price=dirty,
            accrued_interest=accrued,
            ytm=ytm.quantize(OUTPUT_QUANTUM, rounding=ROUND_HALF_EVEN),
            macaulay_duration=macaulay,
            modified_duration=modified,
            convexity=convexity,
            dv01=dv01,
            compounding_frequency=comp_freq,
            compounding_rule=COMPOUNDING_RULE_DESC,
            rounding_rule=ROUNDING_RULE_DESC,
        )


def yield_from_price(
    spec: BondSpec,
    price: Decimal,
    *,
    is_clean: bool = True,
    schedule: Schedule | None = None,
    tolerance: Decimal = Decimal("1e-22"),
    max_iterations: int = 100,
) -> PricingResult:
    """Solve yield-to-maturity from clean or dirty price via safeguarded Newton-Raphson."""
    if not price.is_finite():
        raise ValueError("price must be finite")

    sch = schedule if schedule is not None else generate_schedule(spec)
    remaining = _remaining_cash_flows(spec, sch)
    if not remaining:
        raise ValueError(f"No remaining cash flows after settlement_date {spec.settlement_date}")

    comp_freq = spec.effective_compounding_frequency
    k = comp_freq.periods_per_year
    if k <= 0:
        raise ValueError(f"Compounding frequency must be positive, got {comp_freq.value}")

    with localcontext() as ctx:
        ctx.prec = PRECISION_DIGITS
        ctx.rounding = ROUND_HALF_EVEN

        accrued = accrued_interest(spec, sch)
        target_dirty = price + accrued if is_clean else price
        if target_dirty <= Decimal(0):
            raise ValueError(f"Target dirty price ({target_dirty}) must be strictly positive")

        cf_terms = _time_to_cash_flows(spec, sch, remaining)
        price_tol = tolerance * spec.face_value

        # Establish strict monotonic bracket [lo, hi] where f(lo) >= 0 >= f(hi)
        k_dec = Decimal(k)
        domain_floor = -k_dec + Decimal("1e-9")

        lo = max(domain_floor, Decimal("-0.5") * k_dec)
        f_lo = _evaluate_price_and_derivatives(cf_terms, lo, k)[0] - target_dirty
        while f_lo < Decimal(0):
            next_lo = (lo + domain_floor) / Decimal(2)
            if abs(next_lo - lo) <= Decimal("1e-12"):
                raise ValueError(
                    f"Target dirty price ({target_dirty}) exceeds maximum achievable price below yield {domain_floor}"
                )
            lo = next_lo
            f_lo = _evaluate_price_and_derivatives(cf_terms, lo, k)[0] - target_dirty

        hi = Decimal("0.5")
        f_hi = _evaluate_price_and_derivatives(cf_terms, hi, k)[0] - target_dirty
        while f_hi > Decimal(0):
            hi *= Decimal(2)
            if hi > Decimal("10000"):
                raise ValueError(f"Target dirty price ({target_dirty}) is too low to solve within yield <= 10000")
            f_hi = _evaluate_price_and_derivatives(cf_terms, hi, k)[0] - target_dirty

        # Initial guess clamped inside (lo, hi)
        guess = spec.coupon_rate if spec.coupon_rate > Decimal(0) else Decimal("0.05")
        if guess <= lo or guess >= hi:
            y = (lo + hi) / Decimal(2)
        else:
            y = guess

        for _ in range(max_iterations):
            dirty, dp_dy, _, _ = _evaluate_price_and_derivatives(cf_terms, y, k)
            diff = dirty - target_dirty

            if abs(diff) <= price_tol or abs(hi - lo) <= Decimal("1e-24"):
                break

            if diff > Decimal(0):
                lo = y
            else:
                hi = y

            if dp_dy != Decimal(0):
                y_newton = y - diff / dp_dy
            else:
                y_newton = (lo + hi) / Decimal(2)

            if lo < y_newton < hi:
                y = y_newton
            else:
                y = (lo + hi) / Decimal(2)

        return price_from_yield(spec, y, schedule=sch)
