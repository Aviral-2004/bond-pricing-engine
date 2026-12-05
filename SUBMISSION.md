# Submission Summary

- **Problem Number & Title**: Problem 1 — High-Precision Bond Pricing Engine
- **Candidate Name**: Aviral Srivastava
- **Institution & Roll Number**: VIT Bhopal University — 23BCE11165
- **GitHub Link**: https://github.com/Aviral-2004/bond-pricing-engine
- **Target Commit Hash**: b349c77 (code freeze; latest submission metadata on `main`)

---

## 1. Problem Definition
Institutional bond desks require a deterministic pricing engine that faithfully models complex term sheets (six day-count conventions, business-day adjustments, calendars, end-of-month rolling, stubs, and amortisation), bootstraps zero curves from live market quotes while rejecting bad data, separates secondary-market yield risk from primary-market investor demand elasticity, and scales to 100,000+ instruments without numeric drift.

## 2. Solution Approach with Use Case
A treasury analyst uploads a JSON term sheet via the FastAPI UI to inspect scheduled cash flows, clean/dirty price, accrued interest, YTM, duration, convexity, and DV01, or prices the bond off a bootstrapped par curve plus credit spread. Separately, a syndicate desk feeds primary order-book bids `(price, quantity)` to estimate demand elasticity and expected proceeds across candidate issue prices. Key design trade-offs:
- **Two-tier arithmetic (`Decimal` + `NumPy`)**: `Decimal` (`prec=34`) eliminates binary float drift for single-bond settlement and serves as the ground-truth oracle; `NumPy float64` vectorises 100k+ portfolios with verified parity (`< 1e-9` per 100 face).
- **Pure functions over deep OOP**: Immutable dataclasses and stateless pure functions simplify invariant testing and live explanation.

## 3. User Interface Design
A single plain HTML/CSS/JS page (`ui.html`) served directly by FastAPI with zero frontend build dependencies. Users can upload or edit term-sheet JSON, toggle valuation mode (`YTM`, `Clean Price`, `Dirty Price`, `Zero Curve + Spread`), inspect KPI cards and the cash-flow table, and run log-log order-book regression with a clearly labelled `[SYNTHETIC ORDER-BOOK DATA]` badge, inline SVG demand curve, and explicit validation errors on invalid inputs or out-of-range prices.

## 4. System Architecture & Technical Approach
`validation.py` enforces strict JSON parsing (`NaN`/`Infinity`, unknown keys, and bool-as-int rejected) into frozen `domain.py` dataclasses. `daycount.py` implements `30/360_BOND`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, and `ACT/ACT_ICMA`. `schedule.py` handles BDA, `HolidayCalendar`, `end_of_month`, front/back stubs (ICMA Rule 251), bullet, amortising, and zero-coupon structures. `pricing.py` discounts via $(1+y/k)^{-kt}$, solves YTM using safeguarded Newton-Raphson with bracketed bisection fallback, and reports analytical duration, convexity, and DV01. `curve.py` validates quote timestamps, bootstraps sparse par curves via log-linear discount factors, and solves spreads. `elasticity.py` fits $\ln Q = \alpha + \varepsilon \ln P$ with exact Student-$t$ confidence intervals.

## 5. Invariants, Concurrency & Edge Conditions
Verified via 51 `pytest` cases, `Hypothesis` property tests, and `QuantLib` cross-checks:
- `dirty_price == clean_price + accrued_interest` holds exactly in default 28-digit `Decimal` arithmetic (`1e-15` `ROUND_HALF_EVEN` quantization).
- `price -> yield -> price` round-trips across negative yields, extreme yields, and 1-day-before-maturity.
- Principal repayments sum strictly to `face_value`; bootstrapped curves reprice every input par instrument (`< 1e-22`).
- Stale/future market quotes, non-positive implied DFs, and demand extrapolation outside `[min_price, max_price]` fail fast with HTTP 422.
- All core data structures are frozen and stateless, avoiding shared mutable state under concurrent FastAPI requests, while contiguous `NumPy` reductions preserve bit-identical batch determinism.

## 6. Empirical Benchmarks
Measured by `python -m bondengine.benchmark` on `100,000` regular bonds (`max_periods=20`, 20 runs after 3 warmups, seed `42`, Windows 11 AMD64, 18 logical CPUs, Python 3.12.13, NumPy 2.5.5):
- **p50 latency**: `92.036 ms` (**1,086,525.5 bonds/sec**)
- **p95 latency**: `106.362 ms`
- **p99 latency**: `107.316 ms`

## 7. Trade-offs & Scalability Limits at 10x
At 10x portfolio size (`1,000,000` bonds x `20` periods), each padded `float64` matrix occupies ~`160 MB`, remaining feasible in RAM (~`1 GB` working set) with ~`1s` compute. However, extreme schedule heterogeneity (e.g. mixing 30Y monthly bonds `M=360` with 1Y annual bonds) would inflate `1,000,000 x 360` to `2.88 GB` per matrix due to zero-padding. At 10x heterogeneous scale, bucketing bonds by period-count ranges or switching to CSR jagged cash-flow offsets eliminates padding waste, and sharding stateless batches across worker processes scales throughput linearly.

## 8. AI Assistance Audit Log
**AI Tools Used**: Antigravity coding assistant (Gemini model) for architecture planning, module authoring, test generation, and debugging.
**Real Flaw Caught & Fixed (`AI_LOG.md`)**:
- *Decimal Context Mismatch*: `pricing.py` initially returned raw 34-digit `Decimal` outputs from a local `prec=34` context. In a caller's default 28-digit Python context, `clean_price + accrued_interest` rounded to 28 digits and differed by 1 ULP from 34-digit `dirty_price`. Caught by `test_pricing.py` and fixed by quantizing `accrued_interest` and `clean_price` to `1e-15` (`ROUND_HALF_EVEN`) and setting `dirty_price = clean_price + accrued_interest`.
- Two additional real issues (ICMA BDA discounting divergence vs QuantLib and missing `python-multipart` for file uploads) are logged in `AI_LOG.md`.
