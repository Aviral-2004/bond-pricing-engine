"""Strict JSON loader and validator for bond term sheets."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from typing import Any, TypeVar

from bondengine.domain import (
    AmortisationEntry,
    BondSpec,
    BondType,
    BusinessDayConvention,
    DayCount,
    Frequency,
    HolidayCalendar,
    StubType,
)

EnumT = TypeVar("EnumT", bound=Enum)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")

_ALLOWED_FIELDS = frozenset(
    {
        "bond_id",
        "currency",
        "face_value",
        "issue_date",
        "maturity_date",
        "settlement_date",
        "dated_date",
        "coupon_rate",
        "frequency",
        "day_count",
        "business_day_convention",
        "bond_type",
        "stub_type",
        "first_coupon_date",
        "penultimate_coupon_date",
        "end_of_month",
        "ex_dividend_days",
        "holidays",
        "weekend_days",
        "amortisation_schedule",
        "compounding_frequency",
    }
)

_REQUIRED_FIELDS = (
    "bond_id",
    "currency",
    "face_value",
    "issue_date",
    "maturity_date",
    "settlement_date",
    "coupon_rate",
    "frequency",
    "day_count",
    "business_day_convention",
    "bond_type",
)


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """Single field-level validation failure."""

    field: str
    message: str


class TermSheetValidationError(ValueError):
    """Raised when a term-sheet payload fails schema or domain validation."""

    def __init__(self, issues: list[ValidationIssue]) -> None:
        self.issues = tuple(issues)
        summary = "; ".join(f"{issue.field}: {issue.message}" for issue in self.issues)
        super().__init__(f"Invalid term sheet ({len(self.issues)} error(s)): {summary}")


def _reject_non_finite_json(constant: str) -> Any:
    raise ValueError(f"Non-standard JSON numeric constant not allowed: {constant}")


def _parse_str(raw: Any, field: str, issues: list[ValidationIssue]) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        issues.append(ValidationIssue(field, "must be a non-empty string"))
        return None
    return raw.strip()


def _parse_bool(raw: Any, field: str, issues: list[ValidationIssue]) -> bool | None:
    if not isinstance(raw, bool):
        issues.append(ValidationIssue(field, "must be a boolean"))
        return None
    return raw


def _parse_int(raw: Any, field: str, issues: list[ValidationIssue]) -> int | None:
    if isinstance(raw, bool) or not isinstance(raw, int):
        issues.append(ValidationIssue(field, "must be an integer"))
        return None
    return raw


def _parse_decimal(raw: Any, field: str, issues: list[ValidationIssue]) -> Decimal | None:
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        issues.append(ValidationIssue(field, "must be a decimal number or numeric string"))
        return None
    if isinstance(raw, str) and not raw.strip():
        issues.append(ValidationIssue(field, "must not be an empty string"))
        return None
    try:
        value = Decimal(str(raw).strip())
    except InvalidOperation:
        issues.append(ValidationIssue(field, f"invalid decimal value {raw!r}"))
        return None
    if not value.is_finite():
        issues.append(ValidationIssue(field, "must be finite"))
        return None
    return value


def _parse_date(raw: Any, field: str, issues: list[ValidationIssue]) -> date | None:
    if not isinstance(raw, str) or not _ISO_DATE_RE.match(raw):
        issues.append(ValidationIssue(field, "must be an ISO-8601 date string (YYYY-MM-DD)"))
        return None
    try:
        return date.fromisoformat(raw)
    except ValueError as exc:
        issues.append(ValidationIssue(field, f"invalid calendar date: {exc}"))
        return None


def _parse_enum(raw: Any, enum_cls: type[EnumT], field: str, issues: list[ValidationIssue]) -> EnumT | None:
    if not isinstance(raw, str):
        allowed = ", ".join(m.value for m in enum_cls)
        issues.append(ValidationIssue(field, f"must be one of [{allowed}]"))
        return None
    try:
        return enum_cls(raw)
    except ValueError:
        allowed = ", ".join(m.value for m in enum_cls)
        issues.append(ValidationIssue(field, f"unsupported value {raw!r}; expected one of [{allowed}]"))
        return None


def load_term_sheet_dict(payload: Any) -> BondSpec:
    """Validate a raw dictionary payload and return an immutable BondSpec."""
    if not isinstance(payload, dict):
        raise TermSheetValidationError([ValidationIssue("$", "term sheet root must be a JSON object")])

    issues: list[ValidationIssue] = []

    unknown_keys = sorted(set(payload.keys()) - _ALLOWED_FIELDS)
    for key in unknown_keys:
        issues.append(ValidationIssue(key, "unknown field is not allowed"))

    for req in _REQUIRED_FIELDS:
        if req not in payload:
            issues.append(ValidationIssue(req, "missing required field"))

    bond_id = _parse_str(payload["bond_id"], "bond_id", issues) if "bond_id" in payload else None

    currency: str | None = None
    if "currency" in payload:
        raw_ccy = _parse_str(payload["currency"], "currency", issues)
        if raw_ccy is not None:
            if not _CURRENCY_RE.match(raw_ccy):
                issues.append(ValidationIssue("currency", "must be a 3-letter uppercase ISO currency code"))
            else:
                currency = raw_ccy

    face_value = _parse_decimal(payload["face_value"], "face_value", issues) if "face_value" in payload else None
    if face_value is not None and face_value <= Decimal("0"):
        issues.append(ValidationIssue("face_value", "must be strictly positive"))

    issue_date = _parse_date(payload["issue_date"], "issue_date", issues) if "issue_date" in payload else None
    maturity_date = _parse_date(payload["maturity_date"], "maturity_date", issues) if "maturity_date" in payload else None
    settlement_date = (
        _parse_date(payload["settlement_date"], "settlement_date", issues) if "settlement_date" in payload else None
    )

    dated_date: date | None = issue_date
    if "dated_date" in payload and payload["dated_date"] is not None:
        dated_date = _parse_date(payload["dated_date"], "dated_date", issues)

    coupon_rate = _parse_decimal(payload["coupon_rate"], "coupon_rate", issues) if "coupon_rate" in payload else None
    if coupon_rate is not None and (coupon_rate < Decimal("0") or coupon_rate > Decimal("1")):
        issues.append(ValidationIssue("coupon_rate", "must be a decimal rate in [0, 1] (e.g. 0.075 for 7.5%)"))

    frequency = _parse_enum(payload["frequency"], Frequency, "frequency", issues) if "frequency" in payload else None
    day_count = _parse_enum(payload["day_count"], DayCount, "day_count", issues) if "day_count" in payload else None
    bdc = (
        _parse_enum(payload["business_day_convention"], BusinessDayConvention, "business_day_convention", issues)
        if "business_day_convention" in payload
        else None
    )
    bond_type = _parse_enum(payload["bond_type"], BondType, "bond_type", issues) if "bond_type" in payload else None

    stub_type = StubType.NONE
    if "stub_type" in payload and payload["stub_type"] is not None:
        parsed_stub = _parse_enum(payload["stub_type"], StubType, "stub_type", issues)
        if parsed_stub is not None:
            stub_type = parsed_stub

    first_coupon_date: date | None = None
    if "first_coupon_date" in payload and payload["first_coupon_date"] is not None:
        first_coupon_date = _parse_date(payload["first_coupon_date"], "first_coupon_date", issues)

    penultimate_coupon_date: date | None = None
    if "penultimate_coupon_date" in payload and payload["penultimate_coupon_date"] is not None:
        penultimate_coupon_date = _parse_date(payload["penultimate_coupon_date"], "penultimate_coupon_date", issues)

    end_of_month = False
    if "end_of_month" in payload and payload["end_of_month"] is not None:
        parsed_eom = _parse_bool(payload["end_of_month"], "end_of_month", issues)
        if parsed_eom is not None:
            end_of_month = parsed_eom

    ex_dividend_days = 0
    if "ex_dividend_days" in payload and payload["ex_dividend_days"] is not None:
        parsed_ex = _parse_int(payload["ex_dividend_days"], "ex_dividend_days", issues)
        if parsed_ex is not None:
            if parsed_ex < 0:
                issues.append(ValidationIssue("ex_dividend_days", "must be >= 0"))
            else:
                ex_dividend_days = parsed_ex

    compounding_frequency: Frequency | None = None
    if "compounding_frequency" in payload and payload["compounding_frequency"] is not None:
        compounding_frequency = _parse_enum(
            payload["compounding_frequency"], Frequency, "compounding_frequency", issues
        )
        if compounding_frequency == Frequency.ZERO:
            issues.append(ValidationIssue("compounding_frequency", "must not be 'zero'"))

    holidays_set: set[date] = set()
    if "holidays" in payload and payload["holidays"] is not None:
        raw_holidays = payload["holidays"]
        if not isinstance(raw_holidays, list):
            issues.append(ValidationIssue("holidays", "must be a list of ISO-8601 date strings"))
        else:
            for idx, item in enumerate(raw_holidays):
                parsed = _parse_date(item, f"holidays[{idx}]", issues)
                if parsed is not None:
                    holidays_set.add(parsed)

    weekend_days_set: frozenset[int] = frozenset({5, 6})
    if "weekend_days" in payload and payload["weekend_days"] is not None:
        raw_weekends = payload["weekend_days"]
        if not isinstance(raw_weekends, list):
            issues.append(ValidationIssue("weekend_days", "must be a list of weekday integers (0=Mon..6=Sun)"))
        else:
            parsed_wd: set[int] = set()
            for idx, item in enumerate(raw_weekends):
                wd = _parse_int(item, f"weekend_days[{idx}]", issues)
                if wd is not None:
                    if wd < 0 or wd > 6:
                        issues.append(ValidationIssue(f"weekend_days[{idx}]", "must be between 0 (Mon) and 6 (Sun)"))
                    else:
                        parsed_wd.add(wd)
            if len(parsed_wd) == 7:
                issues.append(ValidationIssue("weekend_days", "cannot mark all 7 days of the week as weekend"))
            else:
                weekend_days_set = frozenset(parsed_wd)

    amortisation_entries: list[AmortisationEntry] = []
    if "amortisation_schedule" in payload and payload["amortisation_schedule"] is not None:
        raw_amort = payload["amortisation_schedule"]
        if not isinstance(raw_amort, list):
            issues.append(ValidationIssue("amortisation_schedule", "must be a list of {date, principal} objects"))
        else:
            for idx, entry in enumerate(raw_amort):
                prefix = f"amortisation_schedule[{idx}]"
                if not isinstance(entry, dict):
                    issues.append(ValidationIssue(prefix, "must be an object with 'date' and 'principal'"))
                    continue
                extra_keys = sorted(set(entry.keys()) - {"date", "principal"})
                for key in extra_keys:
                    issues.append(ValidationIssue(f"{prefix}.{key}", "unknown field is not allowed"))
                if "date" not in entry:
                    issues.append(ValidationIssue(f"{prefix}.date", "missing required field"))
                if "principal" not in entry:
                    issues.append(ValidationIssue(f"{prefix}.principal", "missing required field"))
                edate = _parse_date(entry["date"], f"{prefix}.date", issues) if "date" in entry else None
                eprin = _parse_decimal(entry["principal"], f"{prefix}.principal", issues) if "principal" in entry else None
                if eprin is not None and eprin <= Decimal("0"):
                    issues.append(ValidationIssue(f"{prefix}.principal", "must be strictly positive"))
                if edate is not None and eprin is not None and eprin > Decimal("0"):
                    amortisation_entries.append(AmortisationEntry(payment_date=edate, principal=eprin))

    # Cross-field domain validations
    if issue_date is not None and maturity_date is not None and issue_date >= maturity_date:
        issues.append(ValidationIssue("maturity_date", "must be strictly after issue_date"))

    if dated_date is not None and maturity_date is not None and dated_date >= maturity_date:
        issues.append(ValidationIssue("dated_date", "must be strictly before maturity_date"))

    if issue_date is not None and maturity_date is not None and settlement_date is not None:
        if settlement_date < issue_date:
            issues.append(ValidationIssue("settlement_date", "must be on or after issue_date"))
        if settlement_date >= maturity_date:
            issues.append(ValidationIssue("settlement_date", "must be strictly before maturity_date"))

    if bond_type == BondType.ZERO_COUPON:
        if coupon_rate is not None and coupon_rate != Decimal("0"):
            issues.append(ValidationIssue("coupon_rate", "must be 0 for zero_coupon bonds"))
        if frequency is not None and frequency != Frequency.ZERO:
            issues.append(ValidationIssue("frequency", "must be 'zero' for zero_coupon bonds"))
        if stub_type != StubType.NONE:
            issues.append(ValidationIssue("stub_type", "must be 'none' for zero_coupon bonds"))
        if first_coupon_date is not None:
            issues.append(ValidationIssue("first_coupon_date", "is not valid for zero_coupon bonds"))
        if penultimate_coupon_date is not None:
            issues.append(ValidationIssue("penultimate_coupon_date", "is not valid for zero_coupon bonds"))
    elif bond_type is not None:
        if frequency == Frequency.ZERO:
            issues.append(ValidationIssue("frequency", f"must not be 'zero' for {bond_type.value} bonds"))

    # Stub consistency checks
    anchor_start = dated_date or issue_date
    if first_coupon_date is not None and anchor_start is not None and maturity_date is not None:
        if not (anchor_start < first_coupon_date < maturity_date):
            issues.append(ValidationIssue("first_coupon_date", "must be strictly between dated_date and maturity_date"))
        if stub_type not in (StubType.SHORT_FRONT, StubType.LONG_FRONT):
            issues.append(
                ValidationIssue("stub_type", "must be 'short_front' or 'long_front' when first_coupon_date is set")
            )

    if penultimate_coupon_date is not None and anchor_start is not None and maturity_date is not None:
        if not (anchor_start < penultimate_coupon_date < maturity_date):
            issues.append(
                ValidationIssue("penultimate_coupon_date", "must be strictly between dated_date and maturity_date")
            )
        if stub_type not in (StubType.SHORT_BACK, StubType.LONG_BACK):
            issues.append(
                ValidationIssue("stub_type", "must be 'short_back' or 'long_back' when penultimate_coupon_date is set")
            )

    if first_coupon_date is not None and penultimate_coupon_date is not None:
        if first_coupon_date >= penultimate_coupon_date:
            issues.append(
                ValidationIssue("penultimate_coupon_date", "must be strictly after first_coupon_date")
            )

    if stub_type in (StubType.SHORT_FRONT, StubType.LONG_FRONT) and first_coupon_date is None:
        issues.append(ValidationIssue("first_coupon_date", f"is required when stub_type is '{stub_type.value}'"))
    if stub_type in (StubType.SHORT_BACK, StubType.LONG_BACK) and penultimate_coupon_date is None:
        issues.append(ValidationIssue("penultimate_coupon_date", f"is required when stub_type is '{stub_type.value}'"))

    # Amortisation schedule checks
    if bond_type == BondType.AMORTISING:
        if "amortisation_schedule" not in payload or payload["amortisation_schedule"] is None:
            issues.append(ValidationIssue("amortisation_schedule", "is required for amortising bonds"))
        elif amortisation_entries:
            for idx in range(1, len(amortisation_entries)):
                if amortisation_entries[idx].payment_date <= amortisation_entries[idx - 1].payment_date:
                    issues.append(
                        ValidationIssue(
                            f"amortisation_schedule[{idx}].date",
                            "amortisation dates must be strictly increasing",
                        )
                    )
            if anchor_start is not None and maturity_date is not None:
                for idx, entry in enumerate(amortisation_entries):
                    if entry.payment_date <= anchor_start or entry.payment_date > maturity_date:
                        issues.append(
                            ValidationIssue(
                                f"amortisation_schedule[{idx}].date",
                                "must be strictly after dated_date and on or before maturity_date",
                            )
                        )
            if face_value is not None:
                total_principal = sum((e.principal for e in amortisation_entries), Decimal("0"))
                if total_principal != face_value:
                    issues.append(
                        ValidationIssue(
                            "amortisation_schedule",
                            f"principal repayments sum to {total_principal}, expected face_value {face_value}",
                        )
                    )
    elif amortisation_entries or ("amortisation_schedule" in payload and payload["amortisation_schedule"] is not None):
        issues.append(ValidationIssue("amortisation_schedule", "is only allowed when bond_type is 'amortising'"))

    if issues:
        raise TermSheetValidationError(issues)

    assert bond_id is not None
    assert currency is not None
    assert face_value is not None
    assert issue_date is not None
    assert maturity_date is not None
    assert settlement_date is not None
    assert dated_date is not None
    assert coupon_rate is not None
    assert frequency is not None
    assert day_count is not None
    assert bdc is not None
    assert bond_type is not None

    return BondSpec(
        bond_id=bond_id,
        currency=currency,
        face_value=face_value,
        issue_date=issue_date,
        maturity_date=maturity_date,
        settlement_date=settlement_date,
        dated_date=dated_date,
        coupon_rate=coupon_rate,
        frequency=frequency,
        day_count=day_count,
        business_day_convention=bdc,
        bond_type=bond_type,
        stub_type=stub_type,
        first_coupon_date=first_coupon_date,
        penultimate_coupon_date=penultimate_coupon_date,
        end_of_month=end_of_month,
        ex_dividend_days=ex_dividend_days,
        calendar=HolidayCalendar(holidays=frozenset(holidays_set), weekend_days=weekend_days_set),
        amortisation_schedule=tuple(amortisation_entries),
        compounding_frequency=compounding_frequency,
    )


def load_term_sheet_json(raw_json: str) -> BondSpec:
    """Parse a JSON string and validate it into a BondSpec."""
    try:
        payload = json.loads(raw_json, parse_constant=_reject_non_finite_json)
    except (json.JSONDecodeError, ValueError) as exc:
        raise TermSheetValidationError([ValidationIssue("$", f"malformed JSON: {exc}")]) from exc
    return load_term_sheet_dict(payload)


def load_term_sheet_file(path: str | Path) -> BondSpec:
    """Read a JSON file from disk and validate it into a BondSpec."""
    file_path = Path(path)
    try:
        content = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise TermSheetValidationError([ValidationIssue("$", f"unable to read file {file_path}: {exc}")]) from exc
    return load_term_sheet_json(content)
