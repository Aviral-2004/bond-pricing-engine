# AI Assistance Audit Log

Every real bug, edge-case oversight, or incorrect assumption made during development, how it was discovered, and the fix applied. No fabricated entries.

---

## 2026-12-06 — Phase 8: Missing `python-multipart` Dependency for FastAPI File Upload

- **Bug / Wrong Assumption**: Assumed `fastapi` included multipart form parsing out of the box when adding `POST /api/upload-term-sheet` with `UploadFile` and `Form`. At app import time, FastAPI raised `RuntimeError: Form data requires "python-multipart" to be installed`.
- **How Discovered**: Caught during `pytest` collection on `tests/test_api.py`.
- **Fix**: Added `python-multipart>=0.0.12` to `[project.dependencies]` in `pyproject.toml`, regenerated `uv.lock` via `uv lock`, and re-synced `.venv`.

---

## 2026-12-06 — Phase 4: ACT/ACT_ICMA Discounting Times Under Business-Day Adjustments

- **Bug / Wrong Assumption**: `_time_to_cash_flows` initially accumulated `ACT/ACT_ICMA` discount times along unadjusted `accrual_end` dates even when `business_day_convention` shifted `payment_date` (e.g., `2024-08-31` Saturday moving to `2024-08-30` Friday under `modified_following`). This diverged from actual cash-flow timing and from QuantLib `FixedRateBond` by `0.00267` per `100` face on a Feb 29 EOM bond.
- **How Discovered**: Caught by `test_feb29_eom_modified_following_vs_quantlib` in `tests/test_pricing.py`.
- **Fix**: Updated `ACT/ACT_ICMA` discounting in `src/bondengine/pricing.py` to step across actual `payment_date`s (`settlement_date -> cf[0].payment_date -> cf[1].payment_date ...`) using each period's unadjusted `[accrual_start, accrual_end]` as the ICMA reference period, matching both cash-settlement reality and QuantLib within `< 1e-8`.

---

## 2026-12-06 — Phase 4: Decimal Context Precision Mismatch on `dirty_price == clean_price + accrued_interest`

- **Bug / Wrong Assumption**: `price_from_yield` originally returned raw 34-digit `Decimal` values (`prec=34` inside `localcontext`) without quantizing outputs back into the caller's default 28-digit Python `Decimal` context. As a result, `priced.clean_price + priced.accrued_interest` outside `localcontext` rounded the sum to 28 digits, failing exact equality `priced.dirty_price == priced.clean_price + priced.accrued_interest` by 1 ULP at the 28th digit.
- **How Discovered**: Caught immediately by `tests/test_pricing.py` (`test_price_falls_as_yield_rises_and_round_trip`, `test_ex_dividend_negative_accrued_and_zero_coupon_and_amortising`, and Hypothesis property tests).
- **Fix**: Keep 34-digit `Decimal` precision for all internal discounting, derivative, and Newton-Raphson iterations, then explicitly quantize `accrued_interest` and `clean_price` to `1e-15` (`ROUND_HALF_EVEN`) and set `dirty_price = clean_price + accrued_interest` (and quantize risk measures to `1e-15`). This makes `dirty_price == clean_price + accrued_interest` exact in default 28-digit Decimal arithmetic while preserving sub-`1e-15` round-trip accuracy.

