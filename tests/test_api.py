"""Tests for FastAPI endpoints and single-page HTML UI."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from bondengine.api import app

client = TestClient(app)
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def test_ui_and_health_and_samples() -> None:
    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "High-Precision Bond Pricing Engine" in r_ui.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_samples = client.get("/api/samples")
    assert r_samples.status_code == 200
    body = r_samples.json()
    assert "term_sheet" in body and "market_data" in body and "order_book" in body


def test_price_and_upload_and_curve_endpoints() -> None:
    sample_ts = json.loads((DATA_DIR / "sample_term_sheet.json").read_text(encoding="utf-8"))

    # Yield mode
    r_yield = client.post("/api/price", json={"term_sheet": sample_ts, "mode": "yield", "ytm": "0.0726"})
    assert r_yield.status_code == 200
    data = r_yield.json()
    assert float(data["pricing"]["clean_price"]) > 990.0
    assert len(data["schedule"]) == 14  # 7y semi-annual

    # Clean price -> yield round trip through API
    r_solved = client.post(
        "/api/price",
        json={"term_sheet": sample_ts, "mode": "clean_price", "price": data["pricing"]["clean_price"]},
    )
    assert r_solved.status_code == 200
    assert abs(float(r_solved.json()["pricing"]["ytm"]) - 0.0726) < 1e-6

    # Curve + spread mode
    r_curve = client.post("/api/price", json={"term_sheet": sample_ts, "mode": "curve", "spread": "0.0050"})
    assert r_curve.status_code == 200
    assert r_curve.json()["pricing"]["spread"] == "0.00500000"

    # File upload endpoint
    with (DATA_DIR / "sample_term_sheet.json").open("rb") as fh:
        r_up = client.post(
            "/api/upload-term-sheet",
            files={"file": ("sample_term_sheet.json", fh, "application/json")},
            data={"mode": "yield", "ytm": "0.0726"},
        )
    assert r_up.status_code == 200
    assert r_up.json()["bond"]["bond_id"] == "IN-GSEC-2031-726"

    # Validation error returns 422 with structured issues
    bad_ts = dict(sample_ts, face_value="-100")
    r_bad = client.post("/api/price", json={"term_sheet": bad_ts, "mode": "yield", "ytm": "0.05"})
    assert r_bad.status_code == 422
    assert r_bad.json()["detail"]["issues"]


def test_elasticity_endpoint_and_extrapolation_guard() -> None:
    sample_ob = json.loads((DATA_DIR / "sample_order_book.json").read_text(encoding="utf-8"))
    r_ok = client.post(
        "/api/elasticity",
        json={"order_book": sample_ob, "candidate_prices": [99.0, 100.0, 101.0]},
    )
    assert r_ok.status_code == 200
    res = r_ok.json()
    assert res["model"]["is_synthetic"] is True
    assert res["model"]["elasticity"] < 0.0
    assert len(res["forecasts"]) == 3

    # Out-of-range candidate price returns 422
    r_extrap = client.post(
        "/api/elasticity",
        json={"order_book": sample_ob, "candidate_prices": [105.0]},
    )
    assert r_extrap.status_code == 422
    assert "outside observed" in r_extrap.json()["detail"]["error"]
