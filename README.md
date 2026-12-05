# High-Precision Bond Pricing Engine

Deterministic, high-throughput fixed-income pricing engine built in Python 3.12 for the Yubi Engineering Campus Challenge (Problem 1).

## Architecture

```text
  ui.html (Single Plain HTML/JS Page)
         │
         ▼
  api.py (FastAPI: /api/price, /api/upload-term-sheet, /api/elasticity)
         │
         ├──► batch.py      (NumPy float64 vectorised 100k+ bonds, <1e-9 parity vs Decimal)
         ├──► elasticity.py (Log-log OLS order-book demand elasticity + t-CI, no extrapolation)
         ├──► curve.py      (Market quote freshness checks, par bootstrap, log-linear DF, spread)
         │         │
         ▼         ▼
       pricing.py           (34-digit Decimal reference pricer: YTM, duration, convexity, DV01)
            │
            ▼
       schedule.py          (BDA, holidays, EOM, short/long stubs, bullet/amortising/zero-coupon)
            │
            ▼
       daycount.py          (30/360_BOND, 30E/360, ACT/360, ACT/365F, ACT/ACT_ISDA, ACT/ACT_ICMA)
            │
            ▼
  domain.py & validation.py (Frozen dataclasses, enums, strict JSON loader)
```

## Execution Flow

1. **Term-Sheet Validation (`validation.py`)**: Parses JSON (rejecting `NaN`, `Infinity`, booleans as numbers, unknown fields, invalid dates, and unbalanced amortisation schedules) into an immutable `BondSpec`.
2. **Schedule Generation (`schedule.py` + `daycount.py`)**: Rolls unadjusted accrual periods (`annual`, `semi_annual`, `quarterly`, `monthly`, `zero`) with `end_of_month` and short/long front/back stubs, adjusts `payment_date` via `HolidayCalendar` (`following`, `modified_following`, `preceding`), and tracks remaining principal.
3. **Reference Valuation (`pricing.py`)**: Runs inside `Decimal` (`prec=34`, `ROUND_HALF_EVEN`), discounting by $DF(t) = (1 + y/k)^{-k t}$, solving YTM via safeguarded Newton-Raphson with bracketed bisection fallback, and quantizing outputs to `1e-15` with `dirty_price = clean_price + accrued_interest`.
4. **Curve Bootstrapping (`curve.py`)**: Validates freshness (`as_of - quoted_at <= max_age`), bootstraps par yields via log-linear DF interpolation (repricing every input instrument), and prices bonds with an additive periodic zero spread.
5. **Demand Elasticity (`elasticity.py`)**: Estimates $\ln Q = \alpha + \varepsilon \ln P$ on synthetic order-book data with exact Student-$t$ confidence intervals and blocks extrapolation outside `[min_price, max_price]`.
6. **Batch Engine (`batch.py`)**: Evaluates 100,000+ padded cash-flow matrices in contiguous `float64` NumPy arrays with bit-identical repeatability.
7. **Extensions (`extensions.py`)**: Callable/puttable Yield-to-Worst (`yield_to_worst`) and forward-curve Floating-Rate Notes (`price_frn`, `discount_margin_from_price`).

## Run Commands

### Docker (Clean No-Cache Build & Run)
```bash
make run
```
Equivalent plain Docker commands:
```bash
docker build --no-cache -t bondengine .
docker run --rm -p 8000:8000 bondengine
```
Then open `http://localhost:8000` in your browser.

### Local (`uv`)
```bash
uv sync --frozen --extra dev
uv run pytest -v
uv run python -m bondengine.benchmark
uv run uvicorn bondengine.api:app --host 0.0.0.0 --port 8000
```

## Benchmarks (Measured Locally)
From `uv run python -m bondengine.benchmark` on `100,000` bonds (`max_periods=20`, 20 measured runs after 3 warmups, seed `42`, Windows 11 AMD64, 18 logical CPUs, Python 3.12.13, NumPy 2.5.5):
- **p50**: `92.036 ms` (**1,086,525.5 bonds/sec**)
- **p95**: `106.362 ms`
- **p99**: `107.316 ms`

## QuantLib Cross-Check Notes
Randomized regular bonds across all 6 day counts match `QuantLib` within `< 1e-8` (`< 1e-7` for convexity). One documented convention difference exists: when `ACT/ACT_ICMA` is combined with business-day adjustments moving a coupon `payment_date` earlier than `accrual_start`, QuantLib splits the 1–2 overlap days against a backward notional period, whereas `BondEngine` divides `(prev_pay -> cur_pay)` by the current period's reference length (`~0.00069` per 100 face on a 4y Feb-29 EOM bond).
