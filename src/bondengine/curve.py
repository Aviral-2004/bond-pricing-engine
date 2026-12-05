"""Market data validation, par-yield zero-curve bootstrapping, and curve pricing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
from pathlib import Path
from typing import Any, Sequence

from bondengine.daycount import year_fraction
from bondengine.domain import (
    BondSpec,
    CurvePricingResult,
    DayCount,
    Frequency,
    ParYieldQuote,
    Schedule,
    ZeroCurve,
)
from bondengine.pricing import (
    OUTPUT_QUANTUM,
    PRECISION_DIGITS,
    accrued_interest,
    yield_from_price,
)
from bondengine.schedule import generate_schedule

SPREAD_RULE_DESC = "additive periodic zero spread: DF(t) = (1 + (r_k(t) + s) / k)^(-k * t)"


@dataclass(frozen=True, slots=True)
class MarketDataIssue:
    """Single field-level market data validation issue."""

    field: str
    message: str


class MarketDataValidationError(ValueError):
    """Raised when market quotes are stale, missing, malformed, or produce invalid DFs."""

    def __init__(self, issues: list[MarketDataIssue]) -> None:
        self.issues = tuple(issues)
        summary = "; ".join(f"{issue.field}: {issue.message}" for issue in self.issues)
        super().__init__(f"Invalid market data ({len(self.issues)} error(s)): {summary}")


def _reject_non_finite_json(constant: str) -> Any:
    raise ValueError(f"Non-standard JSON numeric constant not allowed: {constant}")


def _parse_iso_datetime(raw: Any, field: str, issues: list[MarketDataIssue]) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        issues.append(MarketDataIssue(field, "must be an ISO-8601 timestamp string"))
        return None
    try:
        dt = datetime.fromisoformat(raw.strip())
    except ValueError as exc:
        issues.append(MarketDataIssue(field, f"invalid ISO-8601 timestamp: {exc}"))
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _parse_decimal(raw: Any, field: str, issues: list[MarketDataIssue]) -> Decimal | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        issues.append(MarketDataIssue(field, "must be a decimal number or numeric string"))
        return None
    if isinstance(raw, str) and not raw.strip():
        issues.append(MarketDataIssue(field, "must not be empty"))
        return None
    try:
        val = Decimal(str(raw).strip())
    except InvalidOperation:
        issues.append(MarketDataIssue(field, f"invalid decimal value {raw!r}"))
        return None
    if not val.is_finite():
        issues.append(MarketDataIssue(field, "must be finite"))
        return None
    return val


def validate_par_quotes(
    quotes: Sequence[ParYieldQuote],
    *,
    as_of: datetime,
    frequency: Frequency,
    max_age: timedelta = timedelta(hours=24),
) -> list[ParYieldQuote]:
    """Validate par yield quotes for completeness, finiteness, uniqueness, and freshness."""
    if frequency.periods_per_year <= 0:
        raise MarketDataValidationError(
            [MarketDataIssue("frequency", "curve frequency must be positive (annual/semi_annual/quarterly/monthly)")]
        )
    if max_age < timedelta(0):
        raise MarketDataValidationError([MarketDataIssue("max_age", "must be >= 0")])

    as_of_utc = as_of.replace(tzinfo=timezone.utc) if as_of.tzinfo is None else as_of.astimezone(timezone.utc)
    issues: list[MarketDataIssue] = []

    if not quotes:
        raise MarketDataValidationError([MarketDataIssue("quotes", "must contain at least one par yield quote")])

    seen_tenors: set[Decimal] = set()
    k_dec = Decimal(frequency.periods_per_year)
    cleaned: list[ParYieldQuote] = []

    for idx, q in enumerate(quotes):
        prefix = f"quotes[{idx}]"
        if not q.tenor_years.is_finite() or q.tenor_years <= Decimal(0):
            issues.append(MarketDataIssue(f"{prefix}.tenor_years", "must be finite and > 0"))
        elif q.tenor_years in seen_tenors:
            issues.append(MarketDataIssue(f"{prefix}.tenor_years", f"duplicate tenor {q.tenor_years}"))
        else:
            seen_tenors.add(q.tenor_years)

        if not q.par_yield.is_finite() or q.par_yield <= -k_dec:
            issues.append(
                MarketDataIssue(f"{prefix}.par_yield", f"must be finite and > -{k_dec}")
            )

        q_utc = (
            q.quoted_at.replace(tzinfo=timezone.utc)
            if q.quoted_at.tzinfo is None
            else q.quoted_at.astimezone(timezone.utc)
        )
        age = as_of_utc - q_utc
        if age < timedelta(0):
            issues.append(
                MarketDataIssue(
                    f"{prefix}.quoted_at",
                    f"quote timestamp ({q_utc.isoformat()}) is in the future relative to as_of ({as_of_utc.isoformat()})",
                )
            )
        elif age > max_age:
            issues.append(
                MarketDataIssue(
                    f"{prefix}.quoted_at",
                    f"stale quote (age {age} exceeds max_age {max_age})",
                )
            )

        cleaned.append(ParYieldQuote(tenor_years=q.tenor_years, par_yield=q.par_yield, quoted_at=q_utc))

    if issues:
        raise MarketDataValidationError(issues)

    cleaned.sort(key=lambda item: item.tenor_years)
    return cleaned


def _log_linear_df(t: Decimal, t_lo: Decimal, df_lo: Decimal, t_hi: Decimal, df_hi: Decimal) -> Decimal:
    if t == t_lo:
        return df_lo
    if t == t_hi:
        return df_hi
    w = (t - t_lo) / (t_hi - t_lo)
    ln_df = (Decimal(1) - w) * df_lo.ln() + w * df_hi.ln()
    return ln_df.exp()


def discount_factor(curve: ZeroCurve, t: Decimal, *, allow_extrapolation: bool = False) -> Decimal:
    """Evaluate discount factor DF(t) via log-linear interpolation on discount factors."""
    if not t.is_finite() or t < Decimal(0):
        raise ValueError(f"time t must be finite and >= 0, got {t}")
    if t == Decimal(0):
        return Decimal(1)

    max_tenor = curve.tenors[-1]
    if t > max_tenor:
        if not allow_extrapolation:
            raise ValueError(
                f"tenor {t} exceeds maximum bootstrapped curve tenor {max_tenor}; extrapolation disabled"
            )
        # Flat continuous forward extrapolation from last segment
        if len(curve.tenors) >= 2:
            return _log_linear_df(
                t,
                curve.tenors[-2],
                curve.discount_factors[-2],
                curve.tenors[-1],
                curve.discount_factors[-1],
            )
        return (-curve.continuous_zero_rates[-1] * t).exp()

    with localcontext() as ctx:
        ctx.prec = PRECISION_DIGITS
        ctx.rounding = ROUND_HALF_EVEN

        # Find bracketing knots [tenors[i], tenors[i+1]]
        for idx in range(len(curve.tenors) - 1):
            t_lo = curve.tenors[idx]
            t_hi = curve.tenors[idx + 1]
            if t_lo <= t <= t_hi:
                return _log_linear_df(
                    t,
                    t_lo,
                    curve.discount_factors[idx],
                    t_hi,
                    curve.discount_factors[idx + 1],
                )
    raise ValueError(f"Unable to bracket tenor {t} inside curve tenors")


def zero_rate(
    curve: ZeroCurve,
    t: Decimal,
    *,
    compounding: Frequency | None = None,
    allow_extrapolation: bool = False,
) -> Decimal:
    """Return zero rate at time t (continuous if compounding is None, else periodic at compounding)."""
    if t <= Decimal(0):
        raise ValueError(f"t must be strictly positive, got {t}")
    with localcontext() as ctx:
        ctx.prec = PRECISION_DIGITS
        ctx.rounding = ROUND_HALF_EVEN
        df = discount_factor(curve, t, allow_extrapolation=allow_extrapolation)
        if compounding is None:
            return -df.ln() / t
        k = compounding.periods_per_year
        if k <= 0:
            raise ValueError("compounding frequency must be positive")
        k_dec = Decimal(k)
        return k_dec * (df ** (Decimal(-1) / (k_dec * t)) - Decimal(1))


def _par_payment_schedule(tenor: Decimal, dt: Decimal) -> list[tuple[Decimal, Decimal]]:
    """Generate (payment_time, accrual_fraction) pairs backward from tenor at step dt."""
    times: list[Decimal] = []
    cur = tenor
    while cur > Decimal("1e-12"):
        times.append(cur)
        cur -= dt
    times.reverse()

    pairs: list[tuple[Decimal, Decimal]] = []
    prev = Decimal(0)
    for t in times:
        pairs.append((t, t - prev))
        prev = t
    return pairs


def bootstrap_zero_curve(
    quotes: Sequence[ParYieldQuote],
    *,
    curve_date: date,
    as_of: datetime,
    frequency: Frequency = Frequency.SEMI_ANNUAL,
    day_count: DayCount = DayCount.ACT_365F,
    max_age: timedelta = timedelta(hours=24),
) -> ZeroCurve:
    """Bootstrap a ZeroCurve from par yields using log-linear DF interpolation."""
    sorted_quotes = validate_par_quotes(quotes, as_of=as_of, frequency=frequency, max_age=max_age)
    as_of_utc = as_of.replace(tzinfo=timezone.utc) if as_of.tzinfo is None else as_of.astimezone(timezone.utc)

    with localcontext() as ctx:
        ctx.prec = PRECISION_DIGITS
        ctx.rounding = ROUND_HALF_EVEN

        k = Decimal(frequency.periods_per_year)
        dt = Decimal(1) / k

        tenors: list[Decimal] = [Decimal(0)]
        dfs: list[Decimal] = [Decimal(1)]

        for quote in sorted_quotes:
            t_target = quote.tenor_years
            par_rate = quote.par_yield
            pay_schedule = _par_payment_schedule(t_target, dt)

            t_prev = tenors[-1]
            df_prev = dfs[-1]

            known_pv = Decimal(0)
            interp_terms: list[tuple[Decimal, Decimal]] = []  # (weight_in_segment, cashflow_amount)

            for idx, (t_cf, alpha) in enumerate(pay_schedule):
                is_last = idx == len(pay_schedule) - 1
                cf_amt = par_rate * alpha + (Decimal(1) if is_last else Decimal(0))
                if t_cf <= t_prev:
                    # Evaluate from already bootstrapped curve prefix
                    df_known = Decimal(1)
                    if t_cf > Decimal(0):
                        for j in range(len(tenors) - 1):
                            if tenors[j] <= t_cf <= tenors[j + 1]:
                                df_known = _log_linear_df(t_cf, tenors[j], dfs[j], tenors[j + 1], dfs[j + 1])
                                break
                    known_pv += cf_amt * df_known
                else:
                    w = (t_cf - t_prev) / (t_target - t_prev)
                    interp_terms.append((w, cf_amt))

            if len(interp_terms) == 1 and interp_terms[0][0] == Decimal(1):
                # Closed-form step when no intermediate unbootstrapped coupons exist
                last_cf = interp_terms[0][1]
                df_target = (Decimal(1) - known_pv) / last_cf
                if df_target <= Decimal(0):
                    raise MarketDataValidationError(
                        [
                            MarketDataIssue(
                                f"tenor={t_target}",
                                f"implied discount factor ({df_target}) is non-positive",
                            )
                        ]
                    )
            else:
                # Safeguarded Newton/bisection on df_target > 0 so par bond reprices to exactly 1.0
                def par_residual(df_cand: Decimal) -> tuple[Decimal, Decimal]:
                    pv = known_pv
                    dpv_ddf = Decimal(0)
                    for w, amt in interp_terms:
                        if w == Decimal(1):
                            pv += amt * df_cand
                            dpv_ddf += amt
                        else:
                            df_i = (df_prev ** (Decimal(1) - w)) * (df_cand ** w)
                            pv += amt * df_i
                            dpv_ddf += amt * w * (df_i / df_cand)
                    return pv - Decimal(1), dpv_ddf

                # At df=0, pv == known_pv; need known_pv < 1 so a positive root exists
                if known_pv >= Decimal(1):
                    raise MarketDataValidationError(
                        [
                            MarketDataIssue(
                                f"tenor={t_target}",
                                "earlier coupons already exceed par (1.0); implied discount factor <= 0",
                            )
                        ]
                    )

                lo = Decimal("1e-12")
                hi = Decimal("2.0")
                while par_residual(hi)[0] < Decimal(0):
                    hi *= Decimal(2)
                    if hi > Decimal("1e6"):
                        raise MarketDataValidationError(
                            [MarketDataIssue(f"tenor={t_target}", "failed to bracket positive discount factor")]
                        )

                df_target = df_prev * ((-par_rate * (t_target - t_prev)).exp())
                if not (lo < df_target < hi):
                    df_target = (lo + hi) / Decimal(2)

                for _ in range(100):
                    res, deriv = par_residual(df_target)
                    if abs(res) <= Decimal("1e-26") or abs(hi - lo) <= Decimal("1e-26"):
                        break
                    if res < Decimal(0):
                        lo = df_target
                    else:
                        hi = df_target
                    cand = df_target - res / deriv if deriv != Decimal(0) else (lo + hi) / Decimal(2)
                    df_target = cand if lo < cand < hi else (lo + hi) / Decimal(2)

            tenors.append(t_target)
            dfs.append(df_target)

        zero_rates = [Decimal(0)] + [-df.ln() / t for t, df in zip(tenors[1:], dfs[1:])]

        return ZeroCurve(
            curve_date=curve_date,
            as_of=as_of_utc,
            frequency=frequency,
            day_count=day_count,
            tenors=tuple(tenors),
            discount_factors=tuple(dfs),
            continuous_zero_rates=tuple(zero_rates),
        )


def price_par_instrument(curve: ZeroCurve, tenor_years: Decimal, par_yield: Decimal) -> Decimal:
    """Reprice a par instrument of given tenor and coupon rate on the ZeroCurve."""
    with localcontext() as ctx:
        ctx.prec = PRECISION_DIGITS
        ctx.rounding = ROUND_HALF_EVEN
        dt = Decimal(1) / Decimal(curve.frequency.periods_per_year)
        schedule = _par_payment_schedule(tenor_years, dt)
        pv = Decimal(0)
        for idx, (t_cf, alpha) in enumerate(schedule):
            amt = par_yield * alpha + (Decimal(1) if idx == len(schedule) - 1 else Decimal(0))
            pv += amt * discount_factor(curve, t_cf)
        return pv


def _curve_cash_flow_terms(
    spec: BondSpec,
    schedule: Schedule,
    curve: ZeroCurve,
    *,
    allow_extrapolation: bool = False,
) -> list[tuple[Decimal, Decimal, Decimal]]:
    """Return [(t, cash_flow_amount, base_curve_zero_rate_k), ...] for remaining flows."""
    settle = spec.settlement_date
    k = spec.effective_compounding_frequency
    k_dec = Decimal(k.periods_per_year)
    dc = DayCount.ACT_365F if spec.day_count == DayCount.ACT_ACT_ICMA else spec.day_count

    terms: list[tuple[Decimal, Decimal, Decimal]] = []
    for cf in schedule.cash_flows:
        if cf.payment_date <= settle:
            continue
        include_coupon = True
        if spec.ex_dividend_days > 0:
            ex_div_date = cf.payment_date - timedelta(days=spec.ex_dividend_days)
            if settle >= ex_div_date:
                include_coupon = False
        amt = (cf.coupon_amount if include_coupon else Decimal(0)) + cf.principal_amount
        if amt == Decimal(0):
            continue
        t = year_fraction(settle, cf.payment_date, dc)
        df_base = discount_factor(curve, t, allow_extrapolation=allow_extrapolation)
        r_k = k_dec * (df_base ** (Decimal(-1) / (k_dec * t)) - Decimal(1)) if t > Decimal(0) else Decimal(0)
        terms.append((t, amt, r_k))
    return terms


def price_from_curve(
    spec: BondSpec,
    curve: ZeroCurve,
    *,
    spread: Decimal = Decimal(0),
    schedule: Schedule | None = None,
    allow_extrapolation: bool = False,
) -> CurvePricingResult:
    """Price a bond off a ZeroCurve plus an additive periodic zero spread."""
    if not spread.is_finite():
        raise ValueError("spread must be finite")

    sch = schedule if schedule is not None else generate_schedule(spec)
    comp_freq = spec.effective_compounding_frequency
    k_dec = Decimal(comp_freq.periods_per_year)

    with localcontext() as ctx:
        ctx.prec = PRECISION_DIGITS
        ctx.rounding = ROUND_HALF_EVEN

        terms = _curve_cash_flow_terms(spec, sch, curve, allow_extrapolation=allow_extrapolation)
        if not terms:
            raise ValueError(f"No remaining cash flows after settlement_date {spec.settlement_date}")

        dirty_raw = Decimal(0)
        for t, amt, r_k in terms:
            one_plus = Decimal(1) + (r_k + spread) / k_dec
            if one_plus <= Decimal(0):
                raise ValueError(f"Curve zero rate + spread ({r_k + spread}) violates domain (<= -{k_dec})")
            df = one_plus ** (-k_dec * t)
            dirty_raw += amt * df

        accrued_raw = accrued_interest(spec, sch)
        clean_raw = dirty_raw - accrued_raw

        accrued = accrued_raw.quantize(OUTPUT_QUANTUM, rounding=ROUND_HALF_EVEN)
        clean = clean_raw.quantize(OUTPUT_QUANTUM, rounding=ROUND_HALF_EVEN)
        dirty = clean + accrued

        implied = yield_from_price(spec, clean, is_clean=True, schedule=sch)

        return CurvePricingResult(
            bond_id=spec.bond_id,
            currency=spec.currency,
            settlement_date=spec.settlement_date,
            clean_price=clean,
            dirty_price=dirty,
            accrued_interest=accrued,
            spread=spread.quantize(OUTPUT_QUANTUM, rounding=ROUND_HALF_EVEN),
            implied_ytm=implied.ytm,
            compounding_frequency=comp_freq,
            spread_rule=SPREAD_RULE_DESC,
        )


def spread_from_price(
    spec: BondSpec,
    curve: ZeroCurve,
    price: Decimal,
    *,
    is_clean: bool = True,
    schedule: Schedule | None = None,
    allow_extrapolation: bool = False,
    tolerance: Decimal = Decimal("1e-20"),
    max_iterations: int = 100,
) -> CurvePricingResult:
    """Solve additive periodic spread over ZeroCurve matching clean or dirty price."""
    if not price.is_finite():
        raise ValueError("price must be finite")

    sch = schedule if schedule is not None else generate_schedule(spec)
    comp_freq = spec.effective_compounding_frequency
    k_dec = Decimal(comp_freq.periods_per_year)

    with localcontext() as ctx:
        ctx.prec = PRECISION_DIGITS
        ctx.rounding = ROUND_HALF_EVEN

        accrued = accrued_interest(spec, sch)
        target_dirty = price + accrued if is_clean else price
        if target_dirty <= Decimal(0):
            raise ValueError(f"Target dirty price ({target_dirty}) must be strictly positive")

        terms = _curve_cash_flow_terms(spec, sch, curve, allow_extrapolation=allow_extrapolation)
        if not terms:
            raise ValueError(f"No remaining cash flows after settlement_date {spec.settlement_date}")

        min_r = min(r for _, _, r in terms)
        domain_floor = -k_dec - min_r + Decimal("1e-9")
        price_tol = tolerance * spec.face_value

        def eval_spread(s: Decimal) -> tuple[Decimal, Decimal]:
            pv = Decimal(0)
            dpv = Decimal(0)
            for t, amt, r_k in terms:
                one_plus = Decimal(1) + (r_k + s) / k_dec
                df = one_plus ** (-k_dec * t)
                c_pv = amt * df
                pv += c_pv
                dpv -= (t / one_plus) * c_pv
            return pv - target_dirty, dpv

        lo = max(domain_floor, Decimal("-0.5"))
        while eval_spread(lo)[0] < Decimal(0):
            next_lo = (lo + domain_floor) / Decimal(2)
            if abs(next_lo - lo) <= Decimal("1e-12"):
                raise ValueError("Target dirty price exceeds maximum price within spread domain")
            lo = next_lo

        hi = Decimal("0.5")
        while eval_spread(hi)[0] > Decimal(0):
            hi *= Decimal(2)
            if hi > Decimal("1000"):
                raise ValueError("Target dirty price is too low to solve spread <= 1000")

        s = Decimal(0) if lo < Decimal(0) < hi else (lo + hi) / Decimal(2)
        for _ in range(max_iterations):
            diff, deriv = eval_spread(s)
            if abs(diff) <= price_tol or abs(hi - lo) <= Decimal("1e-22"):
                break
            if diff > Decimal(0):
                lo = s
            else:
                hi = s
            cand = s - diff / deriv if deriv != Decimal(0) else (lo + hi) / Decimal(2)
            s = cand if lo < cand < hi else (lo + hi) / Decimal(2)

        return price_from_curve(spec, curve, spread=s, schedule=sch, allow_extrapolation=allow_extrapolation)


def load_market_data_dict(
    payload: Any,
    *,
    max_age: timedelta = timedelta(hours=24),
) -> ZeroCurve:
    """Parse and validate a market-data dictionary and bootstrap a ZeroCurve."""
    if not isinstance(payload, dict):
        raise MarketDataValidationError([MarketDataIssue("$", "market data root must be a JSON object")])

    issues: list[MarketDataIssue] = []
    allowed = {"curve_date", "as_of", "frequency", "day_count", "quotes"}
    for extra in sorted(set(payload.keys()) - allowed):
        issues.append(MarketDataIssue(extra, "unknown field is not allowed"))

    for req in ("curve_date", "as_of", "frequency", "day_count", "quotes"):
        if req not in payload:
            issues.append(MarketDataIssue(req, "missing required field"))

    curve_date: date | None = None
    if "curve_date" in payload:
        raw_cd = payload["curve_date"]
        if not isinstance(raw_cd, str):
            issues.append(MarketDataIssue("curve_date", "must be an ISO-8601 date string"))
        else:
            try:
                curve_date = date.fromisoformat(raw_cd)
            except ValueError as exc:
                issues.append(MarketDataIssue("curve_date", f"invalid date: {exc}"))

    as_of = _parse_iso_datetime(payload["as_of"], "as_of", issues) if "as_of" in payload else None

    freq: Frequency | None = None
    if "frequency" in payload:
        try:
            freq = Frequency(payload["frequency"])
        except ValueError:
            issues.append(MarketDataIssue("frequency", f"unsupported frequency {payload['frequency']!r}"))

    dc: DayCount | None = None
    if "day_count" in payload:
        try:
            dc = DayCount(payload["day_count"])
        except ValueError:
            issues.append(MarketDataIssue("day_count", f"unsupported day_count {payload['day_count']!r}"))

    parsed_quotes: list[ParYieldQuote] = []
    if "quotes" in payload:
        raw_quotes = payload["quotes"]
        if not isinstance(raw_quotes, list):
            issues.append(MarketDataIssue("quotes", "must be a list of quote objects"))
        else:
            for idx, item in enumerate(raw_quotes):
                prefix = f"quotes[{idx}]"
                if not isinstance(item, dict):
                    issues.append(MarketDataIssue(prefix, "must be a JSON object"))
                    continue
                for extra in sorted(set(item.keys()) - {"tenor_years", "par_yield", "quoted_at"}):
                    issues.append(MarketDataIssue(f"{prefix}.{extra}", "unknown field is not allowed"))
                for req in ("tenor_years", "par_yield", "quoted_at"):
                    if req not in item:
                        issues.append(MarketDataIssue(f"{prefix}.{req}", "missing required field"))
                tenor = _parse_decimal(item["tenor_years"], f"{prefix}.tenor_years", issues) if "tenor_years" in item else None
                pyield = _parse_decimal(item["par_yield"], f"{prefix}.par_yield", issues) if "par_yield" in item else None
                qat = _parse_iso_datetime(item["quoted_at"], f"{prefix}.quoted_at", issues) if "quoted_at" in item else None
                if tenor is not None and pyield is not None and qat is not None:
                    parsed_quotes.append(ParYieldQuote(tenor_years=tenor, par_yield=pyield, quoted_at=qat))

    if issues:
        raise MarketDataValidationError(issues)

    assert curve_date is not None and as_of is not None and freq is not None and dc is not None
    return bootstrap_zero_curve(
        parsed_quotes,
        curve_date=curve_date,
        as_of=as_of,
        frequency=freq,
        day_count=dc,
        max_age=max_age,
    )


def load_market_data_json(raw_json: str, *, max_age: timedelta = timedelta(hours=24)) -> ZeroCurve:
    """Parse JSON string and bootstrap a validated ZeroCurve."""
    try:
        payload = json.loads(raw_json, parse_constant=_reject_non_finite_json)
    except (json.JSONDecodeError, ValueError) as exc:
        raise MarketDataValidationError([MarketDataIssue("$", f"malformed JSON: {exc}")]) from exc
    return load_market_data_dict(payload, max_age=max_age)


def load_market_data_file(path: str | Path, *, max_age: timedelta = timedelta(hours=24)) -> ZeroCurve:
    """Load JSON market data from disk and bootstrap a validated ZeroCurve."""
    file_path = Path(path)
    try:
        content = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise MarketDataValidationError([MarketDataIssue("$", f"unable to read file {file_path}: {exc}")]) from exc
    return load_market_data_json(content, max_age=max_age)
