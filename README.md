# Illiquid Asset Valuation & Uncertainty Calibration

A Python prototype for estimating prices of non-actively traded fixed-income instruments and reporting calibrated prediction intervals. This repository implements **Yubi Engineering Campus Challenge – Problem 2**.

> **Data limitation:** The bundled 5,000-row dataset is deterministic synthetic demonstration data. Its metrics are not evidence of real-market pricing accuracy or production readiness.

## Run

Requirements: Python 3.10–3.13.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
make run
```

`make run` installs the pinned runtime dependencies from `requirements.lock`, generates the sample dataset, runs the valuation/evaluation pipeline, and writes results to `artifacts/`. The challenge requires this sample workflow to complete within three minutes; the recorded execution in the development environment is documented in `SUBMISSION.md`.

Run the automated tests:

```bash
pip install -r requirements-dev.lock
pytest -q
```

## What the system does

1. Loads observations from CSV or generates deterministic synthetic demo observations.
2. Validates required fields and separates accepted and rejected rows with source-line reasons.
3. Builds a discounted-cash-flow (DCF) financial baseline and financial risk features.
4. Trains a gradient-boosting residual model to estimate the difference between observed transaction prices and the baseline.
5. Calibrates prediction intervals using a separate chronological calibration partition.
6. Evaluates point-price errors, interval coverage/width, issuer holdouts, temporal integrity and input-stress sensitivity.

The primary interval is normalized split conformal. Asymmetric quantile-conformal and rolling prequential methods are also reported for comparison; they are not silently substituted for the primary method.

## Architecture

- `src/ingestion/` — CSV schema, validation-facing ingestion and synthetic demo data.
- `src/preprocessing/` — row validation and preparation.
- `src/pricing/` — simplified DCF baseline and dated bond cash-flow engine.
- `src/features/` — model and financial risk features.
- `src/models/` — hybrid baseline-plus-residual estimator.
- `src/uncertainty/` — split-conformal, asymmetric quantile and rolling calibration.
- `src/evaluation/` — pricing metrics, diagnostics, stress scenarios and robustness audits.
- `src/api/` — FastAPI request schemas and valuation endpoint.
- `src/cli.py`, `src/pipeline.py` — command-line entry point and end-to-end orchestration.
- `tests/` — unit, edge-case and invariant tests.

## Input data

For training/evaluation with a user CSV:

```bash
python -m src.cli --input-csv path/to/observations.csv --output artifacts_real
```

Required columns:

`bond_id`, `observation_date`, `coupon_rate`, `years_to_maturity`, `face_value`, `benchmark_yield`, `credit_spread`, `credit_rating_score`, `days_since_last_trade`, `trades_30d`, `avg_volume_30d`, `bid_ask_spread_bps`, `issuer_leverage`, `interest_coverage`, `market_volatility`, `observed_price`.

Rates are decimal fractions (0.08 = 8%); prices are per 100 face value. `issuer_id` is optional and is excluded from model features; when supplied, it supports disjoint-issuer evaluation. Invalid rows are recorded in `rejected_rows.csv`; missing required columns fail before processing. Features must use information available as of each observation date.

For dated bond pricing, supply `issue_date`, `maturity_date` and `settlement_date` together. Optional terms are `coupon_frequency` (1, 2, 4 or 12), `day_count` (`ACT/365F`, `ACT/360`, `30/360`) and `business_day_convention` (`FOLLOWING`, `PRECEDING`, `UNADJUSTED`). Partial date sets are rejected. Without dated terms, the demo uses the simplified annual DCF baseline.

## API

Start the API:

```bash
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` and use `POST /v1/valuation`. An example request is in `examples/valuation_request.json`.

## Evaluation and interpretation

The pipeline writes `artifacts/metrics.json`, including chronological split checks, point-price metrics, interval diagnostics, feature ablation, issuer holdout results, input-stress sensitivity and moving-block-bootstrap intervals for aggregate metrics.

Stress scenarios perturb inputs but retain the original observed labels. They measure model sensitivity only; they do **not** measure stressed-market pricing accuracy. Bootstrap intervals describe metric variability under the selected resampling assumptions and do not guarantee performance under structural breaks. Conformal coverage also relies on assumptions that may not hold for dependent, non-stationary financial time series.

## Scope and limitations

The dated bond engine supports coupon schedules, ACT/365F, ACT/360 and 30/360, clean/dirty prices, accrued interest, YTM by bisection, duration, convexity and DV01. Business-day adjustment is weekend-only. The engine is self-contained and has not been independently parity-tested against QuantLib or a market-data vendor. It does not implement holiday calendars, irregular coupon stubs, floating-rate instruments, amortization, embedded options or bootstrapped yield curves. The legacy DCF is intentionally simplified.

Before real-world use, validate against licensed point-in-time market data and independent pricing benchmarks; add market-standard conventions, curve construction, credit/default and recovery treatment, and regime-aware calibration. Do not interpret synthetic results as investment-grade valuations.
