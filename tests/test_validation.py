"""Tests for domain models and strict JSON term-sheet validation."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from bondengine import (
    BondType,
    BusinessDayConvention,
    DayCount,
    Frequency,
    StubType,
    TermSheetValidationError,
    load_term_sheet_dict,
    load_term_sheet_file,
    load_term_sheet_json,
)


def _valid_payload() -> dict:
    return {
        "bond_id": "TEST-BOND-01",
        "currency": "USD",
        "face_value": "1000.00",
        "issue_date": "2024-01-15",
        "maturity_date": "2029-01-15",
        "settlement_date": "2025-07-15",
        "coupon_rate": "0.05",
        "frequency": "semi_annual",
        "day_count": "30/360_BOND",
        "business_day_convention": "modified_following",
        "bond_type": "bullet",
    }


def test_load_sample_term_sheet_file() -> None:
    sample_path = Path(__file__).resolve().parents[1] / "data" / "sample_term_sheet.json"
    spec = load_term_sheet_file(sample_path)
    assert spec.bond_id == "IN-GSEC-2031-726"
    assert spec.currency == "INR"
    assert spec.face_value == Decimal("1000.00")
    assert spec.coupon_rate == Decimal("0.0726")
    assert spec.frequency == Frequency.SEMI_ANNUAL
    assert spec.day_count == DayCount.THIRTY_360_BOND
    assert spec.business_day_convention == BusinessDayConvention.MODIFIED_FOLLOWING
    assert spec.bond_type == BondType.BULLET
    assert date(2026, 8, 15) in spec.calendar.holidays
    assert not spec.calendar.is_business_day(date(2026, 8, 15))
    assert not spec.calendar.is_business_day(date(2026, 7, 18))  # Saturday


def test_dated_date_defaults_to_issue_date() -> None:
    spec = load_term_sheet_dict(_valid_payload())
    assert spec.dated_date == date(2024, 1, 15)
    assert spec.effective_compounding_frequency == Frequency.SEMI_ANNUAL


def test_zero_coupon_validation() -> None:
    payload = _valid_payload()
    payload.update(
        {
            "bond_type": "zero_coupon",
            "coupon_rate": "0",
            "frequency": "zero",
        }
    )
    spec = load_term_sheet_dict(payload)
    assert spec.bond_type == BondType.ZERO_COUPON
    assert spec.effective_compounding_frequency == Frequency.ANNUAL

    bad = dict(payload, coupon_rate="0.02")
    with pytest.raises(TermSheetValidationError) as exc_info:
        load_term_sheet_dict(bad)
    assert any(i.field == "coupon_rate" for i in exc_info.value.issues)


def test_amortising_bond_requires_exact_face_sum() -> None:
    payload = _valid_payload()
    payload.update(
        {
            "bond_type": "amortising",
            "amortisation_schedule": [
                {"date": "2026-01-15", "principal": "400.00"},
                {"date": "2029-01-15", "principal": "600.00"},
            ],
        }
    )
    spec = load_term_sheet_dict(payload)
    assert len(spec.amortisation_schedule) == 2

    bad_sum = dict(
        payload,
        amortisation_schedule=[
            {"date": "2026-01-15", "principal": "400.00"},
            {"date": "2029-01-15", "principal": "599.00"},
        ],
    )
    with pytest.raises(TermSheetValidationError) as exc_info:
        load_term_sheet_dict(bad_sum)
    assert any(i.field == "amortisation_schedule" for i in exc_info.value.issues)


def test_stub_requires_anchor_date() -> None:
    payload = _valid_payload()
    payload["stub_type"] = "short_front"
    with pytest.raises(TermSheetValidationError) as exc_info:
        load_term_sheet_dict(payload)
    assert any(i.field == "first_coupon_date" for i in exc_info.value.issues)

    payload["first_coupon_date"] = "2024-04-15"
    spec = load_term_sheet_dict(payload)
    assert spec.stub_type == StubType.SHORT_FRONT
    assert spec.first_coupon_date == date(2024, 4, 15)


@pytest.mark.parametrize(
    "raw_json",
    [
        "{not json",
        '{"face_value": NaN}',
        '{"face_value": Infinity}',
        "[]",
    ],
)
def test_malformed_or_non_finite_json_rejected(raw_json: str) -> None:
    with pytest.raises(TermSheetValidationError):
        load_term_sheet_json(raw_json)


def test_rejects_unknown_fields_and_bad_dates() -> None:
    payload = _valid_payload()
    payload["coupan_rate"] = "0.05"
    payload["settlement_date"] = "2029-01-15"  # equal to maturity_date
    payload["issue_date"] = "2024-02-30"  # invalid calendar date
    payload["face_value"] = True  # boolean disguised as int

    with pytest.raises(TermSheetValidationError) as exc_info:
        load_term_sheet_dict(payload)
    fields = {i.field for i in exc_info.value.issues}
    assert "coupan_rate" in fields
    assert "issue_date" in fields
    assert "face_value" in fields

    # Also check settlement == maturity rejected when dates are valid
    payload2 = _valid_payload()
    payload2["settlement_date"] = "2029-01-15"
    with pytest.raises(TermSheetValidationError) as exc_info2:
        load_term_sheet_dict(payload2)
    assert any(i.field == "settlement_date" for i in exc_info2.value.issues)


def test_rejects_missing_file() -> None:
    with pytest.raises(TermSheetValidationError):
        load_term_sheet_file("nonexistent_file_12345.json")
