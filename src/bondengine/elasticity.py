"""Investor demand elasticity estimation from order-book data (log-log OLS).

This module is intentionally separate from yield sensitivity (duration/convexity).
- Duration measures secondary-market bond price sensitivity to yield changes.
- Demand elasticity measures primary-market investor quantity demanded Q(P) sensitivity
  to candidate issue prices P via:
      ln(Q) = alpha + elasticity * ln(P) + u
- Silent extrapolation outside [observed_min_price, observed_max_price] is strictly refused.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from bondengine.domain import (
    CandidatePriceForecast,
    DemandElasticityModel,
    OrderBookObservation,
)


@dataclass(frozen=True, slots=True)
class ElasticityIssue:
    """Field-level validation error for order-book or candidate-price inputs."""

    field: str
    message: str


class ElasticityValidationError(ValueError):
    """Raised when order-book data or candidate prices fail domain checks."""

    def __init__(self, issues: list[ElasticityIssue]) -> None:
        self.issues = tuple(issues)
        summary = "; ".join(f"{issue.field}: {issue.message}" for issue in self.issues)
        super().__init__(f"Invalid demand elasticity input ({len(self.issues)} error(s)): {summary}")


def _reject_non_finite_json(constant: str) -> Any:
    raise ValueError(f"Non-standard JSON numeric constant not allowed: {constant}")


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for regularized incomplete beta function I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d

    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            return h
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: int) -> float:
    """Cumulative distribution function of Student's t distribution with df >= 1."""
    if df < 1:
        raise ValueError("df must be >= 1")
    if t == 0.0:
        return 0.5
    x = df / (df + t * t)
    ib = _betainc(0.5 * df, 0.5, x)
    return 1.0 - 0.5 * ib if t > 0.0 else 0.5 * ib


def student_t_ppf(p: float, df: int) -> float:
    """Inverse CDF (quantile) of Student's t distribution for p in (0, 1) and df >= 1."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"probability p must be in (0, 1), got {p}")
    if df < 1:
        raise ValueError("df must be >= 1")
    if p == 0.5:
        return 0.0

    sign = 1.0 if p > 0.5 else -1.0
    target = p if p > 0.5 else 1.0 - p

    lo = 0.0
    hi = 1.0
    while student_t_cdf(hi, df) < target:
        hi *= 2.0

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-13 * max(1.0, hi):
            break
    return sign * 0.5 * (lo + hi)


def fit_demand_elasticity(
    observations: Sequence[OrderBookObservation],
    *,
    confidence_level: float = 0.95,
    is_synthetic: bool = True,
    source_label: str = "synthetic_order_book",
) -> DemandElasticityModel:
    """Estimate demand elasticity via log-log OLS: ln(Q) = alpha + elasticity * ln(P)."""
    issues: list[ElasticityIssue] = []

    if not (0.0 < confidence_level < 1.0) or not math.isfinite(confidence_level):
        issues.append(ElasticityIssue("confidence_level", "must be finite and strictly in (0, 1)"))

    if len(observations) < 3:
        issues.append(
            ElasticityIssue(
                "observations",
                f"need at least 3 observations (df = n - 2 >= 1) to estimate elasticity CI, got {len(observations)}",
            )
        )

    prices: list[float] = []
    quantities: list[float] = []
    for idx, obs in enumerate(observations):
        if not math.isfinite(obs.price) or obs.price <= 0.0:
            issues.append(ElasticityIssue(f"observations[{idx}].price", "must be finite and strictly positive"))
        else:
            prices.append(obs.price)
        if not math.isfinite(obs.quantity) or obs.quantity <= 0.0:
            issues.append(ElasticityIssue(f"observations[{idx}].quantity", "must be finite and strictly positive"))
        else:
            quantities.append(obs.quantity)

    if issues:
        raise ElasticityValidationError(issues)

    n = len(observations)
    xs = [math.log(p) for p in prices]
    ys = [math.log(q) for q in quantities]

    x_bar = sum(xs) / n
    y_bar = sum(ys) / n

    s_xx = sum((x - x_bar) ** 2 for x in xs)
    if s_xx <= 0.0:
        raise ElasticityValidationError(
            [ElasticityIssue("observations", "observed prices must contain at least two distinct values")]
        )

    s_xy = sum((x - x_bar) * (y - y_bar) for x, y in zip(xs, ys))
    s_yy = sum((y - y_bar) ** 2 for y in ys)

    elasticity = s_xy / s_xx
    alpha = y_bar - elasticity * x_bar

    rss = sum((y - (alpha + elasticity * x)) ** 2 for x, y in zip(xs, ys))
    df = n - 2
    s2 = rss / df
    residual_se = math.sqrt(s2)
    se_beta = math.sqrt(s2 / s_xx)

    t_crit = student_t_ppf(0.5 + 0.5 * confidence_level, df)
    ci_lower = elasticity - t_crit * se_beta
    ci_upper = elasticity + t_crit * se_beta

    r_squared = 1.0 - (rss / s_yy) if s_yy > 0.0 else 1.0

    return DemandElasticityModel(
        n_observations=n,
        observed_min_price=min(prices),
        observed_max_price=max(prices),
        intercept_alpha=alpha,
        elasticity=elasticity,
        standard_error=se_beta,
        confidence_level=confidence_level,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        r_squared=r_squared,
        residual_std_error=residual_se,
        mean_log_price=x_bar,
        s_xx=s_xx,
        is_synthetic=is_synthetic,
        source_label=source_label,
    )


def forecast_demand_at_prices(
    model: DemandElasticityModel,
    candidate_prices: Sequence[float],
) -> list[CandidatePriceForecast]:
    """Predict demand and expected proceeds at candidate issue prices.

    Refuses to extrapolate outside [model.observed_min_price, model.observed_max_price].
    """
    if not candidate_prices:
        raise ElasticityValidationError(
            [ElasticityIssue("candidate_prices", "must provide at least one candidate price")]
        )

    issues: list[ElasticityIssue] = []
    for idx, price in enumerate(candidate_prices):
        if not math.isfinite(price) or price <= 0.0:
            issues.append(ElasticityIssue(f"candidate_prices[{idx}]", "must be finite and strictly positive"))
        elif price < model.observed_min_price or price > model.observed_max_price:
            issues.append(
                ElasticityIssue(
                    f"candidate_prices[{idx}]",
                    (
                        f"price {price} lies outside observed order-book range "
                        f"[{model.observed_min_price}, {model.observed_max_price}]; "
                        "silent extrapolation is not permitted"
                    ),
                )
            )
    if issues:
        raise ElasticityValidationError(issues)

    df = model.n_observations - 2
    t_crit = student_t_ppf(0.5 + 0.5 * model.confidence_level, df)
    s2 = model.residual_std_error ** 2

    forecasts: list[CandidatePriceForecast] = []
    for price in candidate_prices:
        x0 = math.log(price)
        y0_hat = model.intercept_alpha + model.elasticity * x0
        se_mean_y0 = math.sqrt(s2 * (1.0 / model.n_observations + ((x0 - model.mean_log_price) ** 2) / model.s_xx))

        q_hat = math.exp(y0_hat)
        q_lo = math.exp(y0_hat - t_crit * se_mean_y0)
        q_hi = math.exp(y0_hat + t_crit * se_mean_y0)

        forecasts.append(
            CandidatePriceForecast(
                candidate_price=price,
                expected_demand=q_hat,
                demand_ci_lower=q_lo,
                demand_ci_upper=q_hi,
                expected_proceeds=price * q_hat,
                proceeds_ci_lower=price * q_lo,
                proceeds_ci_upper=price * q_hi,
            )
        )
    return forecasts


def load_order_book_dict(payload: Any) -> tuple[list[OrderBookObservation], bool, str]:
    """Validate an order-book JSON payload and return (observations, is_synthetic, source_label)."""
    if not isinstance(payload, dict):
        raise ElasticityValidationError([ElasticityIssue("$", "order-book root must be a JSON object")])

    issues: list[ElasticityIssue] = []
    allowed = {"is_synthetic", "source_label", "synthetic_note", "observations"}
    for extra in sorted(set(payload.keys()) - allowed):
        issues.append(ElasticityIssue(extra, "unknown field is not allowed"))

    if "observations" not in payload or not isinstance(payload["observations"], list):
        issues.append(ElasticityIssue("observations", "must be a list of {price, quantity} objects"))

    is_synthetic = payload.get("is_synthetic", True)
    if not isinstance(is_synthetic, bool):
        issues.append(ElasticityIssue("is_synthetic", "must be a boolean"))
        is_synthetic = True

    source_label = payload.get("source_label", "synthetic_order_book")
    if not isinstance(source_label, str) or not source_label.strip():
        issues.append(ElasticityIssue("source_label", "must be a non-empty string"))
        source_label = "synthetic_order_book"

    obs_list: list[OrderBookObservation] = []
    if isinstance(payload.get("observations"), list):
        for idx, item in enumerate(payload["observations"]):
            prefix = f"observations[{idx}]"
            if not isinstance(item, dict):
                issues.append(ElasticityIssue(prefix, "must be an object with 'price' and 'quantity'"))
                continue
            for extra in sorted(set(item.keys()) - {"price", "quantity"}):
                issues.append(ElasticityIssue(f"{prefix}.{extra}", "unknown field is not allowed"))
            raw_p = item.get("price")
            raw_q = item.get("quantity")
            if isinstance(raw_p, bool) or not isinstance(raw_p, (int, float)):
                issues.append(ElasticityIssue(f"{prefix}.price", "must be a finite number"))
                continue
            if isinstance(raw_q, bool) or not isinstance(raw_q, (int, float)):
                issues.append(ElasticityIssue(f"{prefix}.quantity", "must be a finite number"))
                continue
            obs_list.append(OrderBookObservation(price=float(raw_p), quantity=float(raw_q)))

    if issues:
        raise ElasticityValidationError(issues)
    return obs_list, is_synthetic, source_label.strip()


def load_order_book_json(raw_json: str) -> tuple[list[OrderBookObservation], bool, str]:
    """Parse JSON string and validate order-book observations."""
    try:
        payload = json.loads(raw_json, parse_constant=_reject_non_finite_json)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ElasticityValidationError([ElasticityIssue("$", f"malformed JSON: {exc}")]) from exc
    return load_order_book_dict(payload)


def load_order_book_file(path: str | Path) -> tuple[list[OrderBookObservation], bool, str]:
    """Load order-book JSON from disk."""
    file_path = Path(path)
    try:
        content = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ElasticityValidationError([ElasticityIssue("$", f"unable to read file {file_path}: {exc}")]) from exc
    return load_order_book_json(content)
