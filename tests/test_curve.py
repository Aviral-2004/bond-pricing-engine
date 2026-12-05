"""Tests for market data validation, zero-curve bootstrapping, log-linear DFs, and spread over curve."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from bondengine import (
    DayCount,
    Frequency,
    MarketDataValidationError,
    ParYieldQuote,
    bootstrap_zero_curve,
    discount_factor,
    load_market_data_file,
    load_market_data_json,
    load_term_sheet_file,
    price_from_curve,
    price_from_yield,
    price_par_instrument,
    spread_from_price,
    zero_rate,
)


def test_bootstrap_reprices_all_input_par_instruments() -> None:
    sample_path = Path(__file__).resolve().parents[1] / "data" / "sample_market_data.json"
    curve = load_market_data_file(sample_path)

    input_tenors_and_yields = [
        (Decimal("0.5"), Decimal("0.0640")),
        (Decimal("1.0"), Decimal("0.0655")),
        (Decimal("2.0"), Decimal("0.0678")),
        (Decimal("3.0"), Decimal("0.0695")),
        (Decimal("5.0"), Decimal("0.0715")),
        (Decimal("7.0"), Decimal("0.0725")),
        (Decimal("10.0"), Decimal("0.0735")),
    ]
    for tenor, par_y in input_tenors_and_yields:
        repriced = price_par_instrument(curve, tenor, par_y)
        assert abs(repriced - Decimal("1")) < Decimal("1e-22")

    # Discount factors monotonically decrease for positive yields
    for earlier, later in zip(curve.discount_factors[:-1], curve.discount_factors[1:]):
        assert earlier > later > Decimal("0")


def test_log_linear_df_interpolation_implies_piecewise_constant_forward() -> None:
    as_of = datetime(2026, 7, 15, 10, 0, tzinfo=timezone.utc)
    quotes = [
        ParYieldQuote(Decimal("0.5"), Decimal("0.05"), as_of),
        ParYieldQuote(Decimal("1.0"), Decimal("0.06"), as_of),
        ParYieldQuote(Decimal("2.0"), Decimal("0.07"), as_of),
    ]
    curve = bootstrap_zero_curve(quotes, curve_date=date(2026, 7, 15), as_of=as_of)

    df_10 = discount_factor(curve, Decimal("1.0"))
    df_15 = discount_factor(curve, Decimal("1.5"))
    df_20 = discount_factor(curve, Decimal("2.0"))

    # Log-linear midpoint DF(1.5) == sqrt(DF(1.0) * DF(2.0))
    assert abs(df_15 - (df_10 * df_20).sqrt()) < Decimal("1e-26")

    # Continuous zero rate strictly positive and consistent with DF
    z_15 = zero_rate(curve, Decimal("1.5"))
    assert abs((-z_15 * Decimal("1.5")).exp() - df_15) < Decimal("1e-26")

    # Extrapolation past max tenor refused by default
    with pytest.raises(ValueError, match="extrapolation disabled"):
        discount_factor(curve, Decimal("2.5"))


def test_curve_pricing_and_spread_round_trip_and_flat_curve_equivalence() -> None:
    term_path = Path(__file__).resolve().parents[1] / "data" / "sample_term_sheet.json"
    market_path = Path(__file__).resolve().parents[1] / "data" / "sample_market_data.json"
    spec = load_term_sheet_file(term_path)
    curve = load_market_data_file(market_path)

    # Price with 50 bps credit spread, then recover spread from clean price
    spread = Decimal("0.0050")
    res = price_from_curve(spec, curve, spread=spread)
    assert res.dirty_price == res.clean_price + res.accrued_interest
    recovered = spread_from_price(spec, curve, res.clean_price, is_clean=True)
    assert abs(recovered.spread - spread) < Decimal("1e-15")
    assert abs(recovered.dirty_price - res.dirty_price) < Decimal("1e-14")

    # Flat par curve at 6% semi-annual must match flat YTM pricing at 6%
    as_of = datetime(2026, 7, 15, 10, 0, tzinfo=timezone.utc)
    flat_quotes = [
        ParYieldQuote(Decimal(t) / Decimal(2), Decimal("0.06"), as_of) for t in range(1, 21)
    ]
    flat_curve = bootstrap_zero_curve(
        flat_quotes,
        curve_date=date(2026, 7, 15),
        as_of=as_of,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCount.ACT_365F,
    )
    # Match bond day count to ACT/365F for exact flat comparison
    spec_365 = load_term_sheet_file(term_path)
    from dataclasses import replace

    spec_365 = replace(spec_365, day_count=DayCount.ACT_365F)
    res_curve = price_from_curve(spec_365, flat_curve, spread=Decimal("0.01"))
    res_ytm = price_from_yield(spec_365, Decimal("0.07"))
    assert abs(res_curve.clean_price - res_ytm.clean_price) < Decimal("1e-12")


def test_rejects_stale_missing_duplicate_and_invalid_market_data() -> None:
    as_of = datetime(2026, 7, 15, 10, 0, tzinfo=timezone.utc)

    # Stale quote (> 24h old)
    stale_quotes = [
        ParYieldQuote(Decimal("1.0"), Decimal("0.05"), as_of - timedelta(hours=25)),
    ]
    with pytest.raises(MarketDataValidationError, match="stale quote"):
        bootstrap_zero_curve(stale_quotes, curve_date=date(2026, 7, 15), as_of=as_of)

    # Future quote timestamp
    future_quotes = [
        ParYieldQuote(Decimal("1.0"), Decimal("0.05"), as_of + timedelta(minutes=5)),
    ]
    with pytest.raises(MarketDataValidationError, match="future"):
        bootstrap_zero_curve(future_quotes, curve_date=date(2026, 7, 15), as_of=as_of)

    # Duplicate tenors
    dup_quotes = [
        ParYieldQuote(Decimal("1.0"), Decimal("0.05"), as_of),
        ParYieldQuote(Decimal("1.0"), Decimal("0.055"), as_of),
    ]
    with pytest.raises(MarketDataValidationError, match="duplicate tenor"):
        bootstrap_zero_curve(dup_quotes, curve_date=date(2026, 7, 15), as_of=as_of)

    # Empty quotes
    with pytest.raises(MarketDataValidationError, match="at least one"):
        bootstrap_zero_curve([], curve_date=date(2026, 7, 15), as_of=as_of)

    # Implied non-positive discount factor (0.5Y=2% gives DF(0.5)=0.9901, so 1.0Y=250% makes coupon PV > 1.0)
    bad_df_quotes = [
        ParYieldQuote(Decimal("0.5"), Decimal("0.02"), as_of),
        ParYieldQuote(Decimal("1.0"), Decimal("2.50"), as_of),
    ]
    with pytest.raises(MarketDataValidationError, match="non-positive|exceed par"):
        bootstrap_zero_curve(bad_df_quotes, curve_date=date(2026, 7, 15), as_of=as_of)

    # Malformed / NaN / missing field JSON
    with pytest.raises(MarketDataValidationError):
        load_market_data_json('{"quotes": [{"tenor_years": NaN}]}')
    with pytest.raises(MarketDataValidationError, match="missing required"):
        load_market_data_json('{"curve_date": "2026-07-15"}')
