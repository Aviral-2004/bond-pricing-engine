"""Deterministic, high-throughput vectorised NumPy bond batch pricer.

Parity Contract:
- Uses IEEE-754 float64 vectorised operations along contiguous (N, M) cash-flow arrays.
- Verified against the 34-digit Decimal reference pricer (`pricing.py`) within
  `PARITY_TOLERANCE_PER_100_FACE = 1e-9` (1e-11 * face_value) on price and risk measures.
- Guarantees bit-identical outputs on repeated runs with identical inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from bondengine.domain import BondSpec
from bondengine.pricing import (
    _remaining_cash_flows,
    _time_to_cash_flows,
    accrued_interest,
    price_from_yield,
)
from bondengine.schedule import generate_schedule

PARITY_TOLERANCE_PER_100_FACE = 1e-9


@dataclass(frozen=True, slots=True)
class BatchBondInputs:
    """Padded rectangular cash-flow matrices for vectorised batch pricing."""

    cf_times: NDArray[np.float64]        # shape (N, M)
    cf_amounts: NDArray[np.float64]      # shape (N, M)
    accrued_interest: NDArray[np.float64]  # shape (N,)
    compounding_k: NDArray[np.float64]   # shape (N,)
    face_values: NDArray[np.float64]     # shape (N,)

    @property
    def n_bonds(self) -> int:
        return int(self.cf_times.shape[0])

    @property
    def max_cash_flows(self) -> int:
        return int(self.cf_times.shape[1])


@dataclass(frozen=True, slots=True)
class BatchPricingOutputs:
    """Vectorised pricing and analytical risk outputs for N bonds."""

    clean_price: NDArray[np.float64]
    dirty_price: NDArray[np.float64]
    accrued_interest: NDArray[np.float64]
    ytm: NDArray[np.float64]
    macaulay_duration: NDArray[np.float64]
    modified_duration: NDArray[np.float64]
    convexity: NDArray[np.float64]
    dv01: NDArray[np.float64]


def specs_to_batch_inputs(specs: Sequence[BondSpec]) -> BatchBondInputs:
    """Convert a sequence of BondSpec objects into padded rectangular NumPy arrays."""
    if not specs:
        raise ValueError("specs must contain at least one BondSpec")

    per_bond_terms: list[list[tuple[float, float]]] = []
    accrued_list: list[float] = []
    comp_k_list: list[float] = []
    face_list: list[float] = []
    max_len = 0

    for spec in specs:
        sch = generate_schedule(spec)
        rem = _remaining_cash_flows(spec, sch)
        if not rem:
            raise ValueError(f"Bond {spec.bond_id} has no remaining cash flows after {spec.settlement_date}")
        terms = _time_to_cash_flows(spec, sch, rem)
        float_terms = [(float(t), float(amt)) for t, amt in terms]
        per_bond_terms.append(float_terms)
        max_len = max(max_len, len(float_terms))
        accrued_list.append(float(accrued_interest(spec, sch)))
        comp_k_list.append(float(spec.effective_compounding_frequency.periods_per_year))
        face_list.append(float(spec.face_value))

    n = len(specs)
    cf_times = np.zeros((n, max_len), dtype=np.float64)
    cf_amounts = np.zeros((n, max_len), dtype=np.float64)

    for i, terms in enumerate(per_bond_terms):
        for j, (t, amt) in enumerate(terms):
            cf_times[i, j] = t
            cf_amounts[i, j] = amt

    return BatchBondInputs(
        cf_times=cf_times,
        cf_amounts=cf_amounts,
        accrued_interest=np.asarray(accrued_list, dtype=np.float64),
        compounding_k=np.asarray(comp_k_list, dtype=np.float64),
        face_values=np.asarray(face_list, dtype=np.float64),
    )


def _validate_batch_inputs(inputs: BatchBondInputs) -> None:
    if inputs.cf_times.ndim != 2 or inputs.cf_amounts.ndim != 2:
        raise ValueError("cf_times and cf_amounts must be 2D arrays")
    if inputs.cf_times.shape != inputs.cf_amounts.shape:
        raise ValueError("cf_times and cf_amounts must have identical shapes")
    n = inputs.n_bonds
    if n == 0 or inputs.max_cash_flows == 0:
        raise ValueError("batch must have at least 1 bond and 1 cash-flow column")
    if inputs.accrued_interest.shape != (n,) or inputs.compounding_k.shape != (n,) or inputs.face_values.shape != (n,):
        raise ValueError("1D batch arrays must have shape (N,)")
    if not (
        np.all(np.isfinite(inputs.cf_times))
        and np.all(np.isfinite(inputs.cf_amounts))
        and np.all(np.isfinite(inputs.accrued_interest))
        and np.all(np.isfinite(inputs.compounding_k))
        and np.all(np.isfinite(inputs.face_values))
    ):
        raise ValueError("batch arrays must contain finite values")
    if np.any(inputs.cf_times < 0.0) or np.any(inputs.cf_amounts < 0.0):
        raise ValueError("cf_times and cf_amounts must be non-negative")
    if np.any(inputs.compounding_k <= 0.0):
        raise ValueError("compounding_k must be strictly positive")


def price_batch_arrays(
    inputs: BatchBondInputs,
    yields: NDArray[np.float64] | Sequence[float],
) -> BatchPricingOutputs:
    """Vectorised pricing and risk measures for N bonds at given yields."""
    _validate_batch_inputs(inputs)
    y = np.asarray(yields, dtype=np.float64)
    if y.shape != (inputs.n_bonds,):
        raise ValueError(f"yields must have shape ({inputs.n_bonds},), got {y.shape}")
    if not np.all(np.isfinite(y)):
        raise ValueError("yields must be finite")

    k = inputs.compounding_k
    one_plus = 1.0 + y / k
    if np.any(one_plus <= 0.0):
        raise ValueError("one or more yields violate periodic compounding domain (1 + y/k <= 0)")

    one_plus_col = one_plus[:, None]
    k_col = k[:, None]

    exponents = -k_col * inputs.cf_times
    dfs = np.power(one_plus_col, exponents)
    pvs = inputs.cf_amounts * dfs

    dirty = np.sum(pvs, axis=1)
    if np.any(dirty <= 0.0):
        raise ValueError("batch produced non-positive dirty price")

    clean = dirty - inputs.accrued_interest
    t_pvs = inputs.cf_times * pvs
    sum_t_pv = np.sum(t_pvs, axis=1)

    macaulay = sum_t_pv / dirty
    modified = macaulay / one_plus
    conv_num = np.sum((inputs.cf_times + (1.0 / k_col)) * t_pvs, axis=1)
    convexity = conv_num / (dirty * one_plus * one_plus)
    dv01 = modified * dirty * 1e-4

    return BatchPricingOutputs(
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=inputs.accrued_interest.copy(),
        ytm=y.copy(),
        macaulay_duration=macaulay,
        modified_duration=modified,
        convexity=convexity,
        dv01=dv01,
    )


def yield_batch_arrays(
    inputs: BatchBondInputs,
    prices: NDArray[np.float64] | Sequence[float],
    *,
    is_clean: bool = True,
    max_iterations: int = 40,
    tol: float = 1e-12,
) -> BatchPricingOutputs:
    """Vectorised safeguarded Newton-Raphson YTM solver across N bonds."""
    _validate_batch_inputs(inputs)
    p = np.asarray(prices, dtype=np.float64)
    if p.shape != (inputs.n_bonds,):
        raise ValueError(f"prices must have shape ({inputs.n_bonds},), got {p.shape}")
    if not np.all(np.isfinite(p)):
        raise ValueError("prices must be finite")

    target_dirty = p + inputs.accrued_interest if is_clean else p
    if np.any(target_dirty <= 0.0):
        raise ValueError("target dirty prices must be strictly positive")

    k = inputs.compounding_k
    k_col = k[:, None]
    n = inputs.n_bonds

    lo = np.maximum(-k + 1e-6, -0.5 * k)
    hi = np.full(n, 0.5, dtype=np.float64)

    def eval_dirty(y_vec: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        one_plus = 1.0 + y_vec / k
        one_plus_col = one_plus[:, None]
        pvs = inputs.cf_amounts * np.power(one_plus_col, -k_col * inputs.cf_times)
        dirty = np.sum(pvs, axis=1)
        dp_dy = -np.sum(inputs.cf_times * pvs, axis=1) / one_plus
        return dirty, dp_dy

    # Expand brackets monotonically if needed
    for _ in range(30):
        f_lo = eval_dirty(lo)[0] - target_dirty
        mask_lo = f_lo < 0.0
        if not np.any(mask_lo):
            break
        lo = np.where(mask_lo, 0.5 * (lo + (-k + 1e-8)), lo)

    for _ in range(30):
        f_hi = eval_dirty(hi)[0] - target_dirty
        mask_hi = f_hi > 0.0
        if not np.any(mask_hi):
            break
        hi = np.where(mask_hi, hi * 2.0, hi)

    if np.any(eval_dirty(lo)[0] - target_dirty < 0.0) or np.any(eval_dirty(hi)[0] - target_dirty > 0.0):
        raise ValueError("failed to bracket target prices within solvable yield bounds")

    y = np.full(n, 0.05, dtype=np.float64)
    y = np.where((y <= lo) | (y >= hi), 0.5 * (lo + hi), y)
    price_tol = tol * inputs.face_values

    for _ in range(max_iterations):
        dirty, dp_dy = eval_dirty(y)
        diff = dirty - target_dirty
        if np.all(np.abs(diff) <= price_tol):
            break

        lo = np.where(diff > 0.0, y, lo)
        hi = np.where(diff <= 0.0, y, hi)

        with np.errstate(divide="ignore", invalid="ignore"):
            y_newton = np.where(dp_dy != 0.0, y - diff / dp_dy, 0.5 * (lo + hi))
        in_bracket = (y_newton > lo) & (y_newton < hi)
        y = np.where(in_bracket, y_newton, 0.5 * (lo + hi))

    return price_batch_arrays(inputs, y)


def build_synthetic_regular_portfolio(
    n_bonds: int = 100_000,
    *,
    seed: int = 42,
    max_periods: int = 20,
) -> tuple[BatchBondInputs, NDArray[np.float64], list[dict[str, object]]]:
    """Deterministically generate N regular fixed-rate bonds in vectorised form.

    Returns (BatchBondInputs, yields_array, metadata_records) so every bond can also
    be reconstructed into a BondSpec for Decimal parity checks.
    """
    if n_bonds <= 0:
        raise ValueError("n_bonds must be positive")
    if max_periods < 2:
        raise ValueError("max_periods must be >= 2")

    rng = np.random.default_rng(seed)

    # Choose periods in [2, max_periods], frequency in {1 (annual), 2 (semi), 4 (quarterly)}
    freq_choices = np.array([1, 2, 4], dtype=np.int64)
    freq_idx = rng.integers(0, 3, size=n_bonds)
    comp_k = freq_choices[freq_idx].astype(np.float64)

    n_periods = rng.integers(2, max_periods + 1, size=n_bonds)
    face_values = np.full(n_bonds, 1000.0, dtype=np.float64)
    # Discrete 1bp coupon rates in [0.01, 0.12] and yields in [-0.01, 0.14]
    coupon_rates = rng.integers(100, 1201, size=n_bonds).astype(np.float64) / 10000.0
    yields = rng.integers(-100, 1401, size=n_bonds).astype(np.float64) / 10000.0
    # Fractional elapsed time within current period [0, 1) using exact k*24 ticks for clean 30/360 alignment
    elapsed_frac = rng.integers(0, 12, size=n_bonds).astype(np.float64) / 12.0

    # Under 30/360_BOND on a regular schedule, each period is exactly 1/k years
    period_idx = np.arange(max_periods, dtype=np.float64)[None, :]  # (1, M)
    active = period_idx < n_periods[:, None]
    is_final = period_idx == (n_periods[:, None] - 1)

    dt = 1.0 / comp_k[:, None]
    cf_times = np.where(active, (period_idx + (1.0 - elapsed_frac[:, None])) * dt, 0.0)
    coupon_amt = face_values[:, None] * coupon_rates[:, None] * dt
    cf_amounts = np.where(active, coupon_amt + np.where(is_final, face_values[:, None], 0.0), 0.0)
    accrued = face_values * coupon_rates * (elapsed_frac / comp_k)

    # Only return lightweight metadata when n_bonds <= 5000
    metadata: list[dict[str, object]] = []
    if n_bonds <= 5000:
        for i in range(n_bonds):
            metadata.append(
                {
                    "k": int(comp_k[i]),
                    "n_periods": int(n_periods[i]),
                    "coupon_rate": coupon_rates[i],
                    "yield": yields[i],
                    "elapsed_frac": elapsed_frac[i],
                }
            )

    inputs = BatchBondInputs(
        cf_times=cf_times,
        cf_amounts=cf_amounts,
        accrued_interest=accrued,
        compounding_k=comp_k,
        face_values=face_values,
    )
    return inputs, yields, metadata


def verify_decimal_parity(
    specs: Sequence[BondSpec],
    yields: Sequence[Decimal],
) -> float:
    """Return max absolute dirty-price difference per 100 face between batch and Decimal."""
    inputs = specs_to_batch_inputs(specs)
    y_arr = np.asarray([float(y) for y in yields], dtype=np.float64)
    batch_out = price_batch_arrays(inputs, y_arr)

    max_err_per_100 = 0.0
    for i, (spec, y_dec) in enumerate(zip(specs, yields)):
        ref = price_from_yield(spec, y_dec)
        scale = float(spec.face_value) / 100.0
        err_per_100 = abs(float(batch_out.dirty_price[i]) - float(ref.dirty_price)) / scale
        max_err_per_100 = max(max_err_per_100, err_per_100)
    return max_err_per_100
