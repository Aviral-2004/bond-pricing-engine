"""Core immutable domain models for the bond pricing engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from enum import Enum


class DayCount(str, Enum):
    """Supported day-count conventions."""

    THIRTY_360_BOND = "30/360_BOND"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"


class Frequency(str, Enum):
    """Coupon or compounding frequency."""

    ANNUAL = "annual"
    SEMI_ANNUAL = "semi_annual"
    QUARTERLY = "quarterly"
    MONTHLY = "monthly"
    ZERO = "zero"

    @property
    def periods_per_year(self) -> int:
        """Return number of periods per year (0 for zero-coupon)."""
        mapping = {
            Frequency.ANNUAL: 1,
            Frequency.SEMI_ANNUAL: 2,
            Frequency.QUARTERLY: 4,
            Frequency.MONTHLY: 12,
            Frequency.ZERO: 0,
        }
        return mapping[self]

    @property
    def months_per_period(self) -> int:
        """Return number of calendar months per period (0 for zero-coupon)."""
        mapping = {
            Frequency.ANNUAL: 12,
            Frequency.SEMI_ANNUAL: 6,
            Frequency.QUARTERLY: 3,
            Frequency.MONTHLY: 1,
            Frequency.ZERO: 0,
        }
        return mapping[self]


class BusinessDayConvention(str, Enum):
    """Business-day adjustment conventions."""

    FOLLOWING = "following"
    MODIFIED_FOLLOWING = "modified_following"
    PRECEDING = "preceding"
    UNADJUSTED = "unadjusted"


class BondType(str, Enum):
    """Principal repayment structure."""

    BULLET = "bullet"
    AMORTISING = "amortising"
    ZERO_COUPON = "zero_coupon"


class StubType(str, Enum):
    """Schedule stub placement and length."""

    NONE = "none"
    SHORT_FRONT = "short_front"
    LONG_FRONT = "long_front"
    SHORT_BACK = "short_back"
    LONG_BACK = "long_back"


@dataclass(frozen=True, slots=True)
class HolidayCalendar:
    """Business-day calendar combining weekend rules and explicit holiday dates."""

    holidays: frozenset[date] = frozenset()
    weekend_days: frozenset[int] = frozenset({5, 6})  # 5=Saturday, 6=Sunday

    def is_business_day(self, day: date) -> bool:
        """Return True when day is neither a weekend nor a holiday."""
        return day.weekday() not in self.weekend_days and day not in self.holidays


@dataclass(frozen=True, slots=True)
class AmortisationEntry:
    """A scheduled principal repayment on a specific date."""

    payment_date: date
    principal: Decimal


@dataclass(frozen=True, slots=True)
class BondSpec:
    """Validated specification of a fixed-rate, zero-coupon, or amortising bond."""

    bond_id: str
    currency: str
    face_value: Decimal
    issue_date: date
    maturity_date: date
    settlement_date: date
    dated_date: date
    coupon_rate: Decimal
    frequency: Frequency
    day_count: DayCount
    business_day_convention: BusinessDayConvention
    bond_type: BondType
    stub_type: StubType = StubType.NONE
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    end_of_month: bool = False
    ex_dividend_days: int = 0
    calendar: HolidayCalendar = field(default_factory=HolidayCalendar)
    amortisation_schedule: tuple[AmortisationEntry, ...] = ()
    compounding_frequency: Frequency | None = None

    @property
    def effective_compounding_frequency(self) -> Frequency:
        """Return explicit compounding frequency or default based on bond type."""
        if self.compounding_frequency is not None:
            return self.compounding_frequency
        if self.bond_type == BondType.ZERO_COUPON or self.frequency == Frequency.ZERO:
            return Frequency.ANNUAL
        return self.frequency


@dataclass(frozen=True, slots=True)
class CashFlow:
    """Single scheduled coupon and/or principal cash flow."""

    payment_date: date
    accrual_start: date
    accrual_end: date
    coupon_amount: Decimal
    principal_amount: Decimal
    remaining_principal: Decimal

    @property
    def total_amount(self) -> Decimal:
        """Return total cash flow (coupon + principal)."""
        return self.coupon_amount + self.principal_amount


@dataclass(frozen=True, slots=True)
class Schedule:
    """Complete generated cash-flow schedule for a bond."""

    cash_flows: tuple[CashFlow, ...]
    day_count: DayCount
    frequency: Frequency


@dataclass(frozen=True, slots=True)
class PricingResult:
    """Reference pricing and risk output for a single bond in full Decimal precision."""

    bond_id: str
    currency: str
    settlement_date: date
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    ytm: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    compounding_frequency: Frequency
    compounding_rule: str
    rounding_rule: str


@dataclass(frozen=True, slots=True)
class ParYieldQuote:
    """Single par-yield market quote at a tenor in years."""

    tenor_years: Decimal
    par_yield: Decimal
    quoted_at: datetime


@dataclass(frozen=True, slots=True)
class ZeroCurve:
    """Bootstrapped zero curve storing knot tenors and discount factors."""

    curve_date: date
    as_of: datetime
    frequency: Frequency
    day_count: DayCount
    tenors: tuple[Decimal, ...]
    discount_factors: tuple[Decimal, ...]
    continuous_zero_rates: tuple[Decimal, ...]


@dataclass(frozen=True, slots=True)
class CurvePricingResult:
    """Bond price and implied YTM computed against a bootstrapped ZeroCurve."""

    bond_id: str
    currency: str
    settlement_date: date
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    spread: Decimal
    implied_ytm: Decimal
    compounding_frequency: Frequency
    spread_rule: str


@dataclass(frozen=True, slots=True)
class OrderBookObservation:
    """Single observed (price, quantity) point from primary-market order book."""

    price: float
    quantity: float


@dataclass(frozen=True, slots=True)
class DemandElasticityModel:
    """Fitted log-log demand elasticity model ln(Q) = alpha + elasticity * ln(P)."""

    n_observations: int
    observed_min_price: float
    observed_max_price: float
    intercept_alpha: float
    elasticity: float
    standard_error: float
    confidence_level: float
    ci_lower: float
    ci_upper: float
    r_squared: float
    residual_std_error: float
    mean_log_price: float
    s_xx: float
    is_synthetic: bool
    source_label: str


@dataclass(frozen=True, slots=True)
class CandidatePriceForecast:
    """Predicted investor demand and expected proceeds at an in-range candidate price."""

    candidate_price: float
    expected_demand: float
    demand_ci_lower: float
    demand_ci_upper: float
    expected_proceeds: float
    proceeds_ci_lower: float
    proceeds_ci_upper: float

