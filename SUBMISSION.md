- **Candidate Name:** [Kumar Shreenagesh]  
- **Institution & Roll Identifier:** Vellore institute of technology,AP | 23BCE9201 
- **GitHub Repository Link:** [https://github.com/arunksn/Illiquid-Asset-Valuation]  
- **Target Commit Hash:** [afe152f3f1c72869ce462be54927d78c9cb65bfa]

## 1. Problem Definition

Estimate point prices for non-actively traded fixed-income instruments and accompany them with statistically calibrated uncertainty intervals. Sparse or stale transactions make direct reliance on the latest observed price unreliable as benchmark rates, credit conditions and liquidity change.

## 2. Solution Approach with usecase

A user supplies timestamped bond observations through CSV or submits an instrument through the valuation API. The pipeline validates the input, constructs financial and liquidity features, estimates a point price, and returns an uncertainty interval. The point estimator combines a discounted-cash-flow baseline with a gradient-boosted model trained on observed-price residuals. Normalized split conformal is the primary interval method. Asymmetric quantile-conformal and rolling prequential methods are evaluated as alternatives. The DCF-plus-residual design retains a financial reference while allowing data-driven correction; a separate chronological calibration set avoids fitting the conformal correction on the model-training observations.

The bundled data is synthetic and is used only to demonstrate execution. Real pricing claims require licensed, timestamped market observations.

## 3. User Interface

A command-line workflow is provided through `make run`. FastAPI exposes `POST /v1/valuation` and interactive API documentation at `/docs`. No graphical dashboard is included.

## 4. System Architecture & Technical Approach

CSV ingestion validates required fields and records accepted/rejected rows with source-line reasons. Features include bond terms, benchmark yield, credit spread, liquidity, issuer fundamentals and volatility. Financial risk features include Macaulay/modified duration, convexity and DV01. For dated observations, the self-contained bond engine supports coupon schedules, ACT/365F, ACT/360 and 30/360, accrued interest, clean/dirty prices, bisection YTM and repricing-based risk measures. Rows without dated terms use a simplified annual DCF baseline.

A gradient-boosting regressor predicts the residual between observed price and the financial baseline. A conditional error-scale model is trained using chronological out-of-fold residuals. A separate chronological calibration partition determines the finite-sample normalized conformal correction. The pipeline also reports asymmetric quantile-conformal intervals, rolling prequential diagnostics, issuer-disjoint evaluation and moving-block-bootstrap intervals for aggregate metrics.

## 5. Invariants, Concurrency & Edge Conditions

- Predictions and interval endpoints must be finite; lower bounds must not exceed upper bounds.
- Rates are decimal fractions and prices are per 100 face value. Invalid/non-finite values, invalid prices, unsupported ranges and duplicate bond/date keys are rejected.
- Dated terms require issue, maturity and settlement dates together; supported coupon frequencies and day-count conventions are validated.
- Clean price plus accrued interest equals dirty price; YTM round-trip and duration/convexity/DV01 behavior are tested.
- Train, calibration and test dates are strictly ordered and non-overlapping. Calibration observations do not train the point, scale or quantile models.
- Credit-spread, benchmark-yield, stale-trade and liquidity perturbations test finite predictions and ordered intervals. They are sensitivity tests, not stressed-market ground-truth evaluations.

## 6. Empirical Benchmarks & Performance Metrics

On 5,000 deterministic synthetic rows using Python 3.13.5, Linux x86_64 and NumPy 2.3.5, `make run` completed successfully; the observed run time was approximately 6 seconds. The chronological partitions contained 3,000 training, 1,000 calibration and 1,000 test rows. Test MAE was 0.8006 price points and RMSE was 1.2878. Normalized split-conformal coverage was 92.2%, mean interval width 4.2280 and Winkler score 5.0535. A 500-replicate circular moving-block bootstrap gave a 95% MAE interval of 0.7316–0.8717 and coverage interval of 90.5%–93.7%. All results are synthetic demonstrations, not market evidence. Generated dates extend into 2035 and are not historical market observations.

## 7. Trade-Off Analysis & Scalability Limits

The CPU-oriented model and in-memory feature processing favor a reproducible, simple batch workflow. At 10× data scale, feature construction, in-memory data handling and model fitting are expected bottlenecks. Remediation would use partitioned columnar storage, point-in-time feature snapshots, batched inference and separately scaled training/serving. The bond engine does not yet support holiday calendars, irregular market-standard stubs, curve bootstrapping or embedded options. Calibration performance under structural breaks remains unproven.

## 8. AI Assistance Audit Log

ChatGPT was used for design, implementation assistance, debugging and documentation. Python, pytest and Git were used for development and validation. An AI-assisted accrued-interest test initially expected 1.50 for a 90-day ACT/365F period at 6% on 100 face value. Recalculation gives 100 × 0.06 × 90 / 365 = 1.47945; the incorrect test expectation was corrected and the test suite rerun.
