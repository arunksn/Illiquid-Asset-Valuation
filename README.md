# Yubi Engineering Challenge — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

A reproducible prototype for estimating fair prices of illiquid fixed-income instruments and attaching empirically calibrated prediction intervals.

## What is implemented

- Synthetic, deterministic transaction/bond dataset generator for a runnable demo.
- Row-level CSV ingestion with accepted/rejected records, source-line provenance, schema validation, timestamp-safe feature preparation, and liquidity/credit/market features.
- Convention-aware fixed-rate bond engine for dated instruments (coupon schedules, ACT/365F, ACT/360, 30/360, clean/dirty prices, accrued interest, YTM, duration, convexity and DV01); simplified annual DCF retained only for legacy/demo rows without dated terms.
- Hybrid residual-learning model (`HistGradientBoostingRegressor`) on top of the financial baseline.
- Heteroscedastic scale model and normalized split-conformal interval calibration.
- Chronological train/calibration/test split, valuation metrics, interval coverage and width.
- Adversarial input-sensitivity suite for credit-spread, benchmark-rate, stale-trade and liquidity shocks; calibration-drift comparison across chronological test halves.
- Strict train/calibration/test date-boundary audit and moving-block bootstrap confidence intervals for aggregate holdout metrics. These metric intervals are distinct from per-instrument conformal prediction intervals.
- FastAPI valuation endpoint and automated tests for core invariants.

**Important:** The bundled synthetic dataset demonstrates execution, not real-world pricing performance. Replace it with licensed, timestamped market observations before making investment or production claims. The DCF is an explicitly simplified prototype and is not a substitute for instrument-specific conventions, default/recovery modeling, accrued interest, or a validated curve construction process.

## Quick start

Python 3.10–3.12 is required.

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
make run
```

`make run` generates sample data, trains the hybrid model, calibrates 90% intervals, evaluates on a later chronological holdout, and writes artifacts to `artifacts/`. To use a user-supplied CSV, run `python -m src.cli --input-csv path/to/observations.csv --output artifacts_real`. The CSV path never silently falls back to synthetic data. It is designed to run comfortably within the challenge's three-minute sample execution requirement on a typical laptop.

The run also records Python/platform/NumPy versions and a split-integrity report. Aggregate metric confidence intervals use a deterministic circular moving-block bootstrap to retain short-range ordering; they remain descriptive and do not guarantee validity under structural breaks.

Run tests:

```bash
make test
```

Start the API after running `make run`:

```bash
uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000/docs`.

## API example

`POST /v1/valuation`

```json
{
  "bond_id": "DEMO-0001",
  "valuation_date": "2026-10-15",
  "coupon_rate": 0.085,
  "years_to_maturity": 3.5,
  "face_value": 100.0,
  "benchmark_yield": 0.065,
  "credit_spread": 0.018,
  "credit_rating_score": 5,
  "days_since_last_trade": 28,
  "trades_30d": 2,
  "avg_volume_30d": 120000,
  "bid_ask_spread_bps": 85,
  "issuer_leverage": 2.8,
  "interest_coverage": 3.2,
  "market_volatility": 0.16
}
```

The endpoint returns the point estimate, conformal interval, and model metadata. It does not claim the interval is guaranteed for an individual bond.

## Modeling design

1. The financial baseline discounts simplified annual coupon/principal cash flows at benchmark yield plus credit spread. Liquidity is not assigned a hand-weighted pricing premium; the model learns its relationship from observations.
2. A gradient-boosting model predicts the residual between observed transaction price and the baseline.
3. A second model estimates the scale of absolute residual error. The calibration residual is normalized by this scale.
4. A finite-sample split-conformal quantile is calculated on a dedicated chronological calibration set.
5. The calibrated interval is point prediction ± conformal quantile × predicted scale.

The split-conformal finite-sample rank is `ceil((n_cal + 1) * (1 - alpha))`. Coverage interpretation depends on exchangeability; financial time series are dependent and non-stationary, so rolling/time-block calibration and regime monitoring are necessary in real deployments.

## Data contract

Training CSV supplied with `--input-csv` expects:
- `bond_id`, `observation_date`, `coupon_rate`, `years_to_maturity`, `face_value`
- `benchmark_yield`, `credit_spread`, `credit_rating_score`
- `days_since_last_trade`, `trades_30d`, `avg_volume_30d`, `bid_ask_spread_bps`
- `issuer_leverage`, `interest_coverage`, `market_volatility`, `observed_price`

All rate fields are decimal fractions (e.g. 0.08 = 8%). Prices are per 100 face value. Features must be constructed only from information available as of `observation_date`. `issuer_id` is optional and used only for disjoint issuer holdout evaluation, never as a model feature. Invalid rows are written to `rejected_rows.csv` with source line and reason; valid rows are written to `accepted_observations.csv`. Missing required columns fail fast.

## Repository map

- `src/ingestion/`: data contracts and deterministic sample generation
- `src/preprocessing/`: validation and temporal ordering
- `src/features/`: model feature definitions
- `src/pricing/`: financial baseline
- `src/models/`: hybrid point estimator and scale estimator
- `src/uncertainty/`: split-conformal calibration
- `src/evaluation/`: pricing and interval metrics
- `src/api/`: FastAPI request/response and endpoints
- `tests/`: unit and invariant tests

## Generalization and anti-hardcoding safeguards

- No issuer-specific lookup table or memorized bond-price mapping is used.
- The synthetic generator uses a seeded stochastic process and continuous feature relationships; it is only a development fixture.
- The DCF horizon is derived from instrument maturity rather than a fixed maximum year count.
- No hand-weighted liquidity premium is hardcoded into the price; raw liquidity signals are model features.
- When issuer IDs are available, a separate disjoint-issuer train/calibration/test experiment is reported.
- Point-model residual scale is learned from chronological out-of-fold predictions, not in-sample fitted errors.
- Evaluation is chronological; report subgroup coverage and test on issuer/time holdouts when identifiers and sufficient real data are available.
- Liquidity cohorts in diagnostics are reporting groups only; they do not determine prices or interval widths.

## Before a serious submission

- Replace synthetic data with documented real or openly licensed data.
- Add proper coupon schedules, day-count conventions, clean/dirty price handling, accrued interest, callability, seniority, collateral and recovery assumptions.
- Evaluate issuer-held-out and time-held-out performance; report metrics with sample sizes and block-bootstrap uncertainty.
- Add rolling calibration and market-regime stress tests.
- Record actual hardware, Python version, dependency lock, runtime and benchmark results in `SUBMISSION.md`.
- Never fabricate empirical results. The sample report generated by the demo is explicitly labelled synthetic.

Runtime transitive dependencies are pinned in `requirements.lock` for Docker and `make run`; test-only dependencies are pinned separately in `requirements-dev.lock`. The command-line entry point runs directly from the repository, so the required demo path does not need an editable package installation or build-isolation network access.


### CSV ingestion behavior

- `bond_id` and `observation_date` identify an observation; duplicate pairs are rejected after the first source occurrence.
- `credit_rating_score` must be a numeric score on the documented 1–10 scale; map source ratings only using an explicitly documented, independently justified data-preparation process. The engine does not contain an issuer/rating lookup table.
- Required numeric values must be finite. Blank identifiers, malformed dates, missing values, negative liquidity/credit inputs, invalid prices, and unsupported coupon/rate ranges are rejected.
- `issuer_id` is optional and used only to create a disjoint-issuer evaluation split. It is excluded from model features.
- A CSV with missing required columns fails before row processing. For row-level errors, `rejected_rows.csv` records source line and reason; accepted rows are written separately.
- The ingestion smoke test uses generated data with deliberately injected invalid rows. It validates rejection mechanics only; it is not market-data evidence.


## Convention-aware bond pricing engine

For dated observations, provide these optional CSV columns together:
- `issue_date`, `maturity_date`, `settlement_date` (ISO dates)
- `coupon_frequency` (1, 2, 4 or 12; defaults to 2 if omitted)
- `day_count` (`ACT/365F`, `ACT/360`, `30/360`; defaults to `ACT/365F`)
- `business_day_convention` (`FOLLOWING`, `PRECEDING`, `UNADJUSTED`; defaults to `UNADJUSTED`)

When all three dates are supplied, the hybrid model's financial baseline uses the dated cash-flow engine and returns clean price per 100 face value. Partial date sets are rejected. If dates are absent, the explicitly simplified legacy DCF remains active for the synthetic demo. This avoids silently inventing settlement or maturity dates.

The engine supports weekend-only business-day adjustment; it does not yet include jurisdiction-specific holiday calendars, QuantLib parity, irregular first/last coupon stubs, floating-rate notes, amortization, callability, or a bootstrapped term structure. Do not describe those capabilities as implemented. YTM is solved with bracketed bisection. Duration, convexity and DV01 are computed by symmetric repricing.

`examples/observations_template.csv` is the minimal data contract; add the optional dated terms above when available.


### Financial engine scope and known limitations

The dated engine is a self-contained Python implementation and has not been independently parity-tested against QuantLib or a market data vendor. Its convention scope is deliberately limited to the day counts and weekend business-day rules listed above. Before production use, add a jurisdiction-specific holiday calendar, market-standard stub handling, settlement-lag conventions, ex-coupon rules, amortization, callable/putable and floating-rate instruments, curve construction, and independent benchmark parity tests. The engine must not be represented as a full market-standard bond library.

Run the standalone example from the repository root:

```bash
python examples/bond_pricing_example.py
```


## Financial risk feature engineering and ablation

The hybrid model can include four pricing-derived features:
- `macaulay_duration`
- `modified_duration`
- `convexity`
- `dv01_per_100`

For observations with complete issue, maturity and settlement dates, these are computed from the convention-aware dated bond engine. For legacy/demo observations without dated terms, they are estimated by symmetric finite-difference repricing of the documented simplified DCF baseline. Partial dated-term sets fail closed. The finite-difference yield bump is 1 basis point and is explicitly defined in `src/features/build.py`.

The pipeline performs a controlled chronological feature ablation:
- Base: existing bond, credit, liquidity and issuer numeric features.
- Enhanced: exactly the same features plus the four risk features.

Both models use the same chronological train/calibration/test partitions, model family, seed and fitting procedure. `metrics.json` records MAE, RMSE, MAPE and the relative MAE change. This ablation is an empirical result on the selected dataset, not proof that risk features improve every market or issuer segment. Repeat it on real point-in-time data and unseen-issuer holdouts before making market-performance claims.


## Uncertainty calibration methods

The default symmetric method is normalized split conformal: a conditional scale model is trained from chronological out-of-fold residuals, and a finite-sample absolute standardized-residual quantile is estimated on a separate chronological calibration partition.

An additional asymmetric method fits 5th and 95th percentile gradient-boosted residual models using training observations only. Its interval is conformalized on the separate calibration partition using the nonconformity score `max(lower - y, y - upper, 0)`, producing a shared additive correction while retaining asymmetric endpoints.

A rolling prequential diagnostic is also reported on the chronological test partition. At each test index, the interval is calibrated only from previously observed outcomes in a trailing window; after an outcome is observed, it may enter later calibration windows. This is a sequential evaluation protocol, not a guarantee under arbitrary non-stationarity. The ordinary split-conformal result remains the primary exchangeable-sample reference.

Compare empirical coverage, mean interval width and Winkler score together. Coverage alone can be increased trivially by making intervals excessively wide. All coverage results from the built-in generator are synthetic demonstrations, not evidence of market calibration.


## Adversarial generalization and stress diagnostics

The pipeline writes `adversarial_stress` and `calibration_drift` sections to `artifacts/metrics.json`. The stress suite applies paired, deterministic perturbations to the chronological test inputs: credit spread +100bp/+300bp, benchmark yield +/-100bp, stale-trade age +30 days, and a combined liquidity deterioration (stale age x2 +7 days, trade count and volume x0.5, bid-ask spread x1.5 +5bp). These magnitudes are transparent scenario assumptions, not learned valuation rules. For each scenario it reports prediction-change quantiles, median absolute prediction change, interval-width change, and finite/ordered interval invariants.

The calibration-drift diagnostic compares empirical coverage and interval width in the first and second chronological halves of the test set. It is descriptive and does not establish causal regime drift. Stress scenarios do not alter observed target labels: their results measure model sensitivity only and must not be described as stressed-market pricing accuracy or stressed coverage. The synthetic generator remains a demonstration dataset, not market evidence.
