"""Tests for log-log investor demand elasticity estimation, CI, proceeds, and no-extrapolation."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from bondengine import (
    ElasticityValidationError,
    OrderBookObservation,
    fit_demand_elasticity,
    forecast_demand_at_prices,
    load_order_book_file,
    load_order_book_json,
    student_t_ppf,
)


def test_student_t_ppf_matches_known_critical_values() -> None:
    # Standard two-sided 95% (one-sided 0.975) t-quantiles
    assert abs(student_t_ppf(0.975, 1) - 12.7062047364) < 1e-8
    assert abs(student_t_ppf(0.975, 5) - 2.5705818366) < 1e-8
    assert abs(student_t_ppf(0.975, 10) - 2.2281388519) < 1e-8
    assert abs(student_t_ppf(0.975, 30) - 2.0422724563) < 1e-8


def test_exact_log_log_recovery_and_synthetic_order_book() -> None:
    # Exact noise-free power-law Q = 5000 * P^(-2.5)
    prices = [98.0, 99.0, 100.0, 101.0, 102.0]
    obs = [OrderBookObservation(p, 5000.0 * (p ** -2.5)) for p in prices]
    model = fit_demand_elasticity(obs, confidence_level=0.95)

    assert abs(model.elasticity - (-2.5)) < 1e-12
    assert abs(model.intercept_alpha - math.log(5000.0)) < 1e-10
    assert model.r_squared > 0.999999
    assert model.standard_error < 1e-12
    assert model.ci_lower <= model.elasticity <= model.ci_upper

    # Sample synthetic order book from data/
    sample_path = Path(__file__).resolve().parents[1] / "data" / "sample_order_book.json"
    sample_obs, is_syn, label = load_order_book_file(sample_path)
    assert is_syn is True
    assert "SYNTHETIC" in label
    sample_model = fit_demand_elasticity(sample_obs, is_synthetic=is_syn, source_label=label)
    assert sample_model.elasticity < 0.0
    assert sample_model.ci_lower < sample_model.elasticity < sample_model.ci_upper
    assert sample_model.r_squared > 0.95

    candidates = [99.0, 99.5, 100.0, 100.5, 101.0]
    forecasts = forecast_demand_at_prices(sample_model, candidates)
    assert len(forecasts) == len(candidates)
    for earlier, later in zip(forecasts[:-1], forecasts[1:]):
        assert earlier.expected_demand > later.expected_demand
    for f in forecasts:
        assert f.demand_ci_lower <= f.expected_demand <= f.demand_ci_upper
        assert abs(f.expected_proceeds - f.candidate_price * f.expected_demand) < 1e-9


def test_refuses_extrapolation_outside_observed_price_range() -> None:
    obs = [
        OrderBookObservation(99.0, 1500.0),
        OrderBookObservation(100.0, 1200.0),
        OrderBookObservation(101.0, 950.0),
        OrderBookObservation(102.0, 760.0),
    ]
    model = fit_demand_elasticity(obs)

    # Boundaries inclusive work
    boundary_forecasts = forecast_demand_at_prices(model, [99.0, 102.0])
    assert len(boundary_forecasts) == 2

    with pytest.raises(ElasticityValidationError, match="outside observed order-book range"):
        forecast_demand_at_prices(model, [98.99])

    with pytest.raises(ElasticityValidationError, match="outside observed order-book range"):
        forecast_demand_at_prices(model, [102.01])


def test_rejects_insufficient_duplicate_or_invalid_order_book_data() -> None:
    with pytest.raises(ElasticityValidationError, match="at least 3 observations"):
        fit_demand_elasticity([OrderBookObservation(99.0, 100.0), OrderBookObservation(100.0, 90.0)])

    with pytest.raises(ElasticityValidationError, match="distinct"):
        fit_demand_elasticity(
            [
                OrderBookObservation(100.0, 100.0),
                OrderBookObservation(100.0, 110.0),
                OrderBookObservation(100.0, 95.0),
            ]
        )

    with pytest.raises(ElasticityValidationError, match="strictly positive"):
        fit_demand_elasticity(
            [
                OrderBookObservation(99.0, 100.0),
                OrderBookObservation(100.0, 0.0),
                OrderBookObservation(101.0, 80.0),
            ]
        )

    with pytest.raises(ElasticityValidationError):
        load_order_book_json('{"observations": [{"price": NaN, "quantity": 100}]}')
