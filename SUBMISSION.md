Candidate Name: [Kumar Shreenagesh]  
Institution & Roll Identifier: Vellore institute of technology,AP | 23BCE9201 
GitHub Repository Link: [https://github.com/arunksn/Illiquid-Asset-Valuation]  
Target Commit Hash: [SHA]

## 1. Problem Definition
Estimate fair values for non-actively traded fixed-income instruments and return uncertainty intervals with point estimates. Stale transaction prices may not reflect current benchmark rates, credit risk or liquidity.

## 2. Solution Approach
The prototype combines a discounted-cash-flow baseline with gradient-boosted residual learning. A conditional error-scale model supports normalized split-conformal intervals. The user supplies timestamped observations through CSV or a valuation request through the API. The sample run uses deterministic synthetic data; real-world performance claims require licensed, point-in-time market observations.

## 3. User Interface
FastAPI exposes `POST /v1/valuation` and interactive OpenAPI documentation at `/docs`. A separate React dashboard is not included.

## 4. System Architecture & Technical Approach
CSV ingestion validates required fields, rejects malformed rows with source-line reasons, and records accepted/rejected counts. Features cover bond terms, benchmark and credit spreads, liquidity, issuer fundamentals and volatility. Financial risk features include Macaulay/modified duration, convexity and DV01. The dated pricing engine supports coupon schedules, ACT/365F, ACT/360 and 30/360, accrued interest, clean/dirty prices and bisection YTM. Legacy rows without dated terms use a simplified annual DCF baseline.

A gradient-boosting model predicts observed-price residuals. Its conditional error-scale model is trained on chronological out-of-fold residuals. A separate chronological calibration partition determines the finite-sample normalized conformal correction. An alternative asymmetric quantile interval is also evaluated, along with a prequential rolling diagnostic that uses only earlier test outcomes. Issuer-disjoint evaluation is reported separately when identifiers and sufficient issuers exist.

## 5. Invariants, Concurrency & Edge Conditions
- Prediction and interval outputs must be finite; lower bounds cannot exceed upper bounds.
- Rates are decimal fractions and prices are per 100 face value. Invalid/non-finite inputs, non-positive face value/maturity and duplicate bond/date keys are rejected.
- Dated terms require issue, maturity and settlement dates together. Supported frequencies and day-count conventions are validated.
- Clean price plus accrued interest equals dirty price; YTM round-trip and duration/convexity/DV01 invariants are tested.
- Train, calibration and test date ranges must be strictly ordered and non-overlapping. Calibration labels do not fit the point, scale or quantile models.
- Credit (+100/+300bp), benchmark (+/-100bp), staleness (+30 days) and liquidity perturbations test finite outputs and interval ordering. These are sensitivity tests, not stressed-market ground-truth evaluations.
- Chronological calibration drift and a moving-block bootstrap quantify descriptive holdout metric variability; neither guarantees validity under structural breaks.

## 6. Empirical Benchmarks & Performance
On 5,000 deterministic synthetic rows using Python 3.13.5, Linux x86_64 and NumPy 2.3.5, the pipeline completed in 4.19 seconds. Chronological partitions were 3,000/1,000/1,000. Test MAE was 0.8006 price points and RMSE 1.2878. Normalized split-conformal coverage was 92.2%, mean interval width 4.2280 and Winkler score 5.0535. A 500-replicate circular moving-block bootstrap gave a 95% MAE interval of 0.7316–0.8717 and coverage interval of 90.5%–93.7%. These are synthetic demonstration results, not market evidence. The reported demo dates extend into 2035 because the generator creates one daily row per sample; they are not historical market observations.

## 7. Trade-Off Analysis & Scalability Limits
The CPU-friendly model and in-memory feature construction favor reproducible batch evaluation. At 10× data scale, feature construction and model fitting become the primary bottlenecks. Use partitioned columnar storage, persisted point-in-time feature snapshots, batched inference, and separate training from serving. Production calibration needs rolling time blocks, regime monitoring and real issuer/time holdouts. The self-contained bond engine does not support holiday calendars, irregular market-standard stubs, curve bootstrapping or embedded options.

## 8. AI Assistance Audit Log
ChatGPT was used for design, implementation assistance, debugging and documentation; Python, pytest and Git were used for development and validation. One AI-assisted accrued-interest test initially expected 1.50 for a 90-day ACT/365F period at 6% on 100 face value. Recalculation gives 100 × 0.06 × 90 / 365 = 1.47945, so the test expectation was corrected. The test suite was then rerun.
