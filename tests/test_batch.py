"""Tests for high-throughput vectorised NumPy batch pricing, determinism, and Decimal parity."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pytest

from bondengine import (
    PARITY_TOLERANCE_PER_100_FACE,
    BondType,
    DayCount,
    Frequency,
    build_synthetic_regular_portfolio,
    load_term_sheet_dict,
    price_batch_arrays,
    price_from_yield,
    specs_to_batch_inputs,
    verify_decimal_parity,
    yield_batch_arrays,
)


def _diverse_specs_and_yields() -> tuple[list, list[Decimal]]:
    specs = []
    yields = []

    configs = [
        ("B-30360", DayCount.THIRTY_360_BOND, Frequency.SEMI_ANNUAL, "0.0600", "2025-04-15", Decimal("0.0725")),
        ("B-30E", DayCount.THIRTY_E_360, Frequency.ANNUAL, "0.0550", "2024-08-31", Decimal("0.0450")),
        ("B-ACT360", DayCount.ACT_360, Frequency.QUARTERLY, "0.0400", "2024-02-29", Decimal("-0.0150")),
        ("B-ACT365", DayCount.ACT_365F, Frequency.MONTHLY, "0.0825", "2025-07-15", Decimal("0.1200")),
        ("B-ISDA", DayCount.ACT_ACT_ISDA, Frequency.SEMI_ANNUAL, "0.0700", "2024-12-30", Decimal("0.0700")),
        ("B-ICMA", DayCount.ACT_ACT_ICMA, Frequency.SEMI_ANNUAL, "0.0650", "2025-01-15", Decimal("0.0800")),
    ]
    for bid, dc, freq, cpn, settle, y in configs:
        specs.append(
            load_term_sheet_dict(
                {
                    "bond_id": bid,
                    "currency": "USD",
                    "face_value": "1000.00",
                    "issue_date": "2024-01-15",
                    "maturity_date": "2029-01-15",
                    "settlement_date": settle,
                    "coupon_rate": cpn,
                    "frequency": freq.value,
                    "day_count": dc.value,
                    "business_day_convention": "modified_following",
                    "bond_type": BondType.BULLET.value,
                }
            )
        )
        yields.append(y)

    # Add zero-coupon and amortising bonds
    specs.append(
        load_term_sheet_dict(
            {
                "bond_id": "B-ZCB",
                "currency": "USD",
                "face_value": "1000.00",
                "issue_date": "2024-01-15",
                "maturity_date": "2029-01-15",
                "settlement_date": "2025-03-01",
                "coupon_rate": "0",
                "frequency": "zero",
                "day_count": "ACT/365F",
                "business_day_convention": "unadjusted",
                "bond_type": "zero_coupon",
            }
        )
    )
    yields.append(Decimal("0.055"))

    specs.append(
        load_term_sheet_dict(
            {
                "bond_id": "B-AMORT",
                "currency": "USD",
                "face_value": "1000.00",
                "issue_date": "2024-01-15",
                "maturity_date": "2026-01-15",
                "settlement_date": "2024-06-01",
                "coupon_rate": "0.06",
                "frequency": "semi_annual",
                "day_count": "30/360_BOND",
                "business_day_convention": "unadjusted",
                "bond_type": "amortising",
                "amortisation_schedule": [
                    {"date": "2024-07-15", "principal": "250"},
                    {"date": "2025-01-15", "principal": "250"},
                    {"date": "2025-07-15", "principal": "250"},
                    {"date": "2026-01-15", "principal": "250"},
                ],
            }
        )
    )
    yields.append(Decimal("0.068"))

    return specs, yields


def test_batch_parity_against_decimal_reference() -> None:
    specs, yields = _diverse_specs_and_yields()
    max_err_per_100 = verify_decimal_parity(specs, yields)
    assert max_err_per_100 < PARITY_TOLERANCE_PER_100_FACE

    inputs = specs_to_batch_inputs(specs)
    y_arr = np.asarray([float(y) for y in yields], dtype=np.float64)
    out = price_batch_arrays(inputs, y_arr)

    for i, (spec, y_dec) in enumerate(zip(specs, yields)):
        ref = price_from_yield(spec, y_dec)
        scale = float(spec.face_value) / 100.0
        assert abs(out.clean_price[i] - float(ref.clean_price)) / scale < PARITY_TOLERANCE_PER_100_FACE
        assert abs(out.dirty_price[i] - float(ref.dirty_price)) / scale < PARITY_TOLERANCE_PER_100_FACE
        assert abs(out.accrued_interest[i] - float(ref.accrued_interest)) / scale < PARITY_TOLERANCE_PER_100_FACE
        assert abs(out.macaulay_duration[i] - float(ref.macaulay_duration)) < 1e-10
        assert abs(out.modified_duration[i] - float(ref.modified_duration)) < 1e-10
        assert abs(out.convexity[i] - float(ref.convexity)) < 1e-9
        assert abs(out.dv01[i] - float(ref.dv01)) / scale < 1e-12

    # Batch yield solver round-trip
    solved = yield_batch_arrays(inputs, out.clean_price, is_clean=True)
    assert np.max(np.abs(solved.ytm - y_arr)) < 1e-11


def test_batch_100k_bonds_deterministic_and_monotonic() -> None:
    n_bonds = 100_000
    inputs_a, yields_a, _ = build_synthetic_regular_portfolio(n_bonds=n_bonds, seed=123, max_periods=20)
    inputs_b, yields_b, _ = build_synthetic_regular_portfolio(n_bonds=n_bonds, seed=123, max_periods=20)

    out_1 = price_batch_arrays(inputs_a, yields_a)
    out_2 = price_batch_arrays(inputs_b, yields_b)

    # Bit-identical output on repeated runs
    assert np.array_equal(out_1.dirty_price, out_2.dirty_price)
    assert np.array_equal(out_1.clean_price, out_2.clean_price)
    assert np.array_equal(out_1.macaulay_duration, out_2.macaulay_duration)
    assert np.array_equal(out_1.modified_duration, out_2.modified_duration)
    assert np.array_equal(out_1.convexity, out_2.convexity)
    assert np.array_equal(out_1.dv01, out_2.dv01)

    assert out_1.dirty_price.shape == (n_bonds,)
    assert np.all(np.isfinite(out_1.dirty_price))
    assert np.all(out_1.dirty_price > 0.0)
    assert np.all(out_1.macaulay_duration > 0.0)
    assert np.all(out_1.convexity > 0.0)

    # Parallel yield shock +10bps must reduce every bond price
    out_up = price_batch_arrays(inputs_a, yields_a + 0.0010)
    assert np.all(out_up.dirty_price < out_1.dirty_price)
    assert np.all(out_up.clean_price < out_1.clean_price)


def test_batch_validation_errors() -> None:
    specs, yields = _diverse_specs_and_yields()
    inputs = specs_to_batch_inputs(specs)
    with pytest.raises(ValueError, match="shape"):
        price_batch_arrays(inputs, [0.05])
    bad_y = np.asarray([float(y) for y in yields], dtype=np.float64)
    bad_y[0] = -10.0
    with pytest.raises(ValueError, match="compounding domain"):
        price_batch_arrays(inputs, bad_y)
