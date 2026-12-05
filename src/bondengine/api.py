"""FastAPI application and single-page HTML UI for the Bond Pricing Engine."""

from __future__ import annotations

import json
from datetime import timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from bondengine.curve import (
    MarketDataValidationError,
    load_market_data_dict,
    load_market_data_file,
    price_from_curve,
)
from bondengine.domain import BondSpec
from bondengine.elasticity import (
    ElasticityValidationError,
    fit_demand_elasticity,
    forecast_demand_at_prices,
    load_order_book_dict,
)
from bondengine.pricing import (
    COMPOUNDING_RULE_DESC,
    ROUNDING_RULE_DESC,
    price_from_yield,
    round_display,
    yield_from_price,
)
from bondengine.schedule import generate_schedule
from bondengine.validation import TermSheetValidationError, load_term_sheet_dict

_PACKAGE_DIR = Path(__file__).resolve().parent
_DATA_DIR = next(
    (p for p in (_PACKAGE_DIR.parents[1] / "data", Path.cwd() / "data") if p.exists()),
    _PACKAGE_DIR.parents[1] / "data",
)
_UI_PATH = _PACKAGE_DIR / "ui.html"

app = FastAPI(
    title="Bond Pricing Engine",
    version="0.1.0",
    description="Deterministic high-precision bond pricing engine, zero-curve bootstrapper, batch pricer, and demand elasticity estimator.",
)


class PriceRequest(BaseModel):
    """Request payload for /api/price."""

    term_sheet: dict[str, Any]
    mode: str = Field(default="yield", pattern="^(yield|clean_price|dirty_price|curve)$")
    ytm: str | float | int | None = "0.0700"
    price: str | float | int | None = None
    spread: str | float | int | None = "0.0000"
    market_data: dict[str, Any] | None = None


class ElasticityRequest(BaseModel):
    """Request payload for /api/elasticity."""

    order_book: dict[str, Any]
    candidate_prices: list[float]
    confidence_level: float = 0.95


def _to_decimal(val: str | float | int | None, field_name: str) -> Decimal:
    if val is None or isinstance(val, bool):
        raise HTTPException(status_code=422, detail={"error": f"{field_name} is required", "issues": []})
    try:
        dec = Decimal(str(val).strip())
    except InvalidOperation as exc:
        raise HTTPException(
            status_code=422,
            detail={"error": f"Invalid decimal for {field_name}: {val!r}", "issues": []},
        ) from exc
    if not dec.is_finite():
        raise HTTPException(status_code=422, detail={"error": f"{field_name} must be finite", "issues": []})
    return dec


def _evaluate_bond(
    spec: BondSpec,
    *,
    mode: str,
    ytm: str | float | int | None,
    price: str | float | int | None,
    spread: str | float | int | None,
    market_data: dict[str, Any] | None,
) -> dict[str, Any]:
    schedule = generate_schedule(spec)

    if mode == "yield":
        y_dec = _to_decimal(ytm, "ytm")
        res = price_from_yield(spec, y_dec, schedule=schedule)
        pricing_payload = {
            "mode": mode,
            "clean_price": str(round_display(res.clean_price, 6)),
            "dirty_price": str(round_display(res.dirty_price, 6)),
            "accrued_interest": str(round_display(res.accrued_interest, 6)),
            "ytm": str(round_display(res.ytm, 8)),
            "macaulay_duration": str(round_display(res.macaulay_duration, 6)),
            "modified_duration": str(round_display(res.modified_duration, 6)),
            "convexity": str(round_display(res.convexity, 6)),
            "dv01": str(round_display(res.dv01, 6)),
            "spread": None,
            "compounding_frequency": res.compounding_frequency.value,
            "compounding_rule": res.compounding_rule,
            "rounding_rule": res.rounding_rule,
        }
    elif mode in ("clean_price", "dirty_price"):
        p_dec = _to_decimal(price, "price")
        res = yield_from_price(spec, p_dec, is_clean=(mode == "clean_price"), schedule=schedule)
        pricing_payload = {
            "mode": mode,
            "clean_price": str(round_display(res.clean_price, 6)),
            "dirty_price": str(round_display(res.dirty_price, 6)),
            "accrued_interest": str(round_display(res.accrued_interest, 6)),
            "ytm": str(round_display(res.ytm, 8)),
            "macaulay_duration": str(round_display(res.macaulay_duration, 6)),
            "modified_duration": str(round_display(res.modified_duration, 6)),
            "convexity": str(round_display(res.convexity, 6)),
            "dv01": str(round_display(res.dv01, 6)),
            "spread": None,
            "compounding_frequency": res.compounding_frequency.value,
            "compounding_rule": res.compounding_rule,
            "rounding_rule": res.rounding_rule,
        }
    elif mode == "curve":
        s_dec = _to_decimal(spread if spread is not None else "0", "spread")
        if market_data is not None:
            curve = load_market_data_dict(market_data, max_age=timedelta(days=3650))
        else:
            sample_mkt = _DATA_DIR / "sample_market_data.json"
            curve = load_market_data_file(sample_mkt, max_age=timedelta(days=3650))
        curve_res = price_from_curve(spec, curve, spread=s_dec, schedule=schedule)
        risk_res = price_from_yield(spec, curve_res.implied_ytm, schedule=schedule)
        pricing_payload = {
            "mode": mode,
            "clean_price": str(round_display(curve_res.clean_price, 6)),
            "dirty_price": str(round_display(curve_res.dirty_price, 6)),
            "accrued_interest": str(round_display(curve_res.accrued_interest, 6)),
            "ytm": str(round_display(curve_res.implied_ytm, 8)),
            "macaulay_duration": str(round_display(risk_res.macaulay_duration, 6)),
            "modified_duration": str(round_display(risk_res.modified_duration, 6)),
            "convexity": str(round_display(risk_res.convexity, 6)),
            "dv01": str(round_display(risk_res.dv01, 6)),
            "spread": str(round_display(curve_res.spread, 8)),
            "compounding_frequency": curve_res.compounding_frequency.value,
            "compounding_rule": f"{COMPOUNDING_RULE_DESC}; {curve_res.spread_rule}",
            "rounding_rule": ROUNDING_RULE_DESC,
        }
    else:
        raise HTTPException(status_code=422, detail={"error": f"Unsupported mode {mode!r}", "issues": []})

    cash_flows = [
        {
            "period": idx + 1,
            "payment_date": cf.payment_date.isoformat(),
            "accrual_start": cf.accrual_start.isoformat(),
            "accrual_end": cf.accrual_end.isoformat(),
            "coupon_amount": str(round_display(cf.coupon_amount, 6)),
            "principal_amount": str(round_display(cf.principal_amount, 6)),
            "total_amount": str(round_display(cf.total_amount, 6)),
            "remaining_principal": str(round_display(cf.remaining_principal, 6)),
        }
        for idx, cf in enumerate(schedule.cash_flows)
    ]

    return {
        "bond": {
            "bond_id": spec.bond_id,
            "currency": spec.currency,
            "face_value": str(spec.face_value),
            "settlement_date": spec.settlement_date.isoformat(),
            "maturity_date": spec.maturity_date.isoformat(),
            "bond_type": spec.bond_type.value,
            "frequency": spec.frequency.value,
            "day_count": spec.day_count.value,
            "business_day_convention": spec.business_day_convention.value,
        },
        "pricing": pricing_payload,
        "schedule": cash_flows,
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the single plain HTML UI."""
    return HTMLResponse(content=_UI_PATH.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok", "version": "0.1.0"}


@app.get("/api/samples")
def samples() -> dict[str, Any]:
    """Return built-in sample term sheet, market data, and clearly labelled synthetic order book."""
    return {
        "term_sheet": json.loads((_DATA_DIR / "sample_term_sheet.json").read_text(encoding="utf-8")),
        "market_data": json.loads((_DATA_DIR / "sample_market_data.json").read_text(encoding="utf-8")),
        "order_book": json.loads((_DATA_DIR / "sample_order_book.json").read_text(encoding="utf-8")),
    }


@app.post("/api/price")
def price_endpoint(req: PriceRequest) -> dict[str, Any]:
    """Validate term sheet JSON, generate cash-flow schedule, and compute price + risk measures."""
    try:
        spec = load_term_sheet_dict(req.term_sheet)
        return _evaluate_bond(
            spec,
            mode=req.mode,
            ytm=req.ytm,
            price=req.price,
            spread=req.spread,
            market_data=req.market_data,
        )
    except TermSheetValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "error": str(exc),
                "issues": [{"field": i.field, "message": i.message} for i in exc.issues],
            },
        ) from exc
    except MarketDataValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "error": str(exc),
                "issues": [{"field": i.field, "message": i.message} for i in exc.issues],
            },
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"error": str(exc), "issues": []}) from exc


@app.post("/api/upload-term-sheet")
async def upload_term_sheet(
    file: UploadFile = File(...),
    mode: str = Form("yield"),
    ytm: str | None = Form("0.0700"),
    price: str | None = Form(None),
    spread: str | None = Form("0.0000"),
) -> dict[str, Any]:
    """Upload a JSON term-sheet file and return schedule, price, yield, and risk measures."""
    raw_bytes = await file.read()
    try:
        raw_text = raw_bytes.decode("utf-8")
        payload = json.loads(raw_text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=422, detail={"error": f"Malformed JSON upload: {exc}", "issues": []}) from exc

    try:
        spec = load_term_sheet_dict(payload)
        return _evaluate_bond(
            spec,
            mode=mode,
            ytm=ytm,
            price=price,
            spread=spread,
            market_data=None,
        )
    except TermSheetValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "error": str(exc),
                "issues": [{"field": i.field, "message": i.message} for i in exc.issues],
            },
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"error": str(exc), "issues": []}) from exc


@app.post("/api/elasticity")
def elasticity_endpoint(req: ElasticityRequest) -> dict[str, Any]:
    """Estimate log-log investor demand elasticity and forecast demand/proceeds at candidate prices."""
    try:
        observations, is_synthetic, source_label = load_order_book_dict(req.order_book)
        model = fit_demand_elasticity(
            observations,
            confidence_level=req.confidence_level,
            is_synthetic=is_synthetic,
            source_label=source_label,
        )
        forecasts = forecast_demand_at_prices(model, req.candidate_prices)
    except ElasticityValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "error": str(exc),
                "issues": [{"field": i.field, "message": i.message} for i in exc.issues],
            },
        ) from exc

    return {
        "model": {
            "n_observations": model.n_observations,
            "observed_min_price": model.observed_min_price,
            "observed_max_price": model.observed_max_price,
            "intercept_alpha": round(model.intercept_alpha, 6),
            "elasticity": round(model.elasticity, 6),
            "standard_error": round(model.standard_error, 6),
            "confidence_level": model.confidence_level,
            "ci_lower": round(model.ci_lower, 6),
            "ci_upper": round(model.ci_upper, 6),
            "r_squared": round(model.r_squared, 6),
            "residual_std_error": round(model.residual_std_error, 6),
            "is_synthetic": model.is_synthetic,
            "source_label": model.source_label,
        },
        "observations": [{"price": o.price, "quantity": o.quantity} for o in observations],
        "forecasts": [
            {
                "candidate_price": f.candidate_price,
                "expected_demand": round(f.expected_demand, 2),
                "demand_ci_lower": round(f.demand_ci_lower, 2),
                "demand_ci_upper": round(f.demand_ci_upper, 2),
                "expected_proceeds": round(f.expected_proceeds, 2),
                "proceeds_ci_lower": round(f.proceeds_ci_lower, 2),
                "proceeds_ci_upper": round(f.proceeds_ci_upper, 2),
            }
            for f in forecasts
        ],
    }
