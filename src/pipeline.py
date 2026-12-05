import json
from pathlib import Path
import joblib
import numpy as np
from src.ingestion.synthetic import generate_synthetic_data
from src.ingestion.csv_source import load_observations_with_rejections
from src.preprocessing.validation import validate_frame
from src.models.hybrid import HybridValuationModel
from src.uncertainty.conformal import NormalizedSplitConformal
from src.evaluation.metrics import regression_metrics, interval_metrics
from src.evaluation.diagnostics import coverage_by_liquidity
from src.evaluation.stress import run_stress_suite, calibration_drift_diagnostic
from src.uncertainty.quantile import QuantileResidualModel, AsymmetricSplitConformal
from src.uncertainty.rolling import rolling_normalized_conformal
from src.evaluation.robustness import temporal_split_audit, block_bootstrap_metric_intervals
from src.features.build import BASE_MODEL_FEATURES, RISK_FEATURES
import platform

def chronological_split(frame):
    n = len(frame)
    a, b = int(n*.60), int(n*.80)
    if a < 1 or b <= a or b >= n:
        raise ValueError("Insufficient rows for chronological split")
    return frame.iloc[:a].copy(), frame.iloc[a:b].copy(), frame.iloc[b:].copy()

def issuer_group_split(frame, seed=42):
    """Disjoint issuer split: train/calibration/test issuers never overlap."""
    if "issuer_id" not in frame.columns:
        return None
    issuers = np.asarray(sorted(frame["issuer_id"].dropna().unique()))
    if len(issuers) < 10:
        return None
    rng = np.random.default_rng(seed)
    rng.shuffle(issuers)
    n_train = max(1, int(len(issuers) * .60))
    n_cal = max(1, int(len(issuers) * .20))
    train_ids = set(issuers[:n_train])
    cal_ids = set(issuers[n_train:n_train+n_cal])
    test_ids = set(issuers[n_train+n_cal:])
    if not test_ids:
        return None
    return tuple(
        frame[frame["issuer_id"].isin(ids)].sort_values("observation_date").copy()
        for ids in (train_ids, cal_ids, test_ids)
    )

def run_pipeline(rows=5000, output="artifacts", seed=42, input_csv=None):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if input_csv:
        frame, rejected, ingestion_report = load_observations_with_rejections(input_csv)
        rejected.to_csv(out / "rejected_rows.csv", index=False)
        if frame.empty:
            raise ValueError("No valid observations remain after CSV validation")
        frame.to_csv(out / "accepted_observations.csv", index=False)
        data_notice = "USER-SUPPLIED CSV; verify source licensing, point-in-time integrity and market representativeness"
    else:
        frame = validate_frame(generate_synthetic_data(rows, seed))
        ingestion_report = {
            "source_file": "deterministic_synthetic_generator",
            "source_rows": int(len(frame)),
            "accepted_rows": int(len(frame)),
            "rejected_rows": 0
        }
        rejected = None
        data_notice = "SYNTHETIC DEMONSTRATION DATA — not market evidence"
    if len(frame) < 300:
        raise ValueError(f"At least 300 valid observations are required; received {len(frame)}")
    train, calibration, test = chronological_split(frame)
    split_audit = temporal_split_audit(train, calibration, test)
    model = HybridValuationModel().fit(train, train["observed_price"].to_numpy())
    cal_pred, cal_scale = model.predict(calibration)
    calibrator = NormalizedSplitConformal(alpha=.10).fit(
        calibration["observed_price"].to_numpy(), cal_pred, cal_scale
    )
    test_pred, test_scale = model.predict(test)
    lower, upper = calibrator.predict_interval(test_pred, test_scale)

    # Asymmetric quantile model: fit only on training labels, conformalize
    # using the separate chronological calibration partition.
    quantile_model = QuantileResidualModel().fit(
        train, train["observed_price"].to_numpy(), model.baseline(train)
    )
    q_cal_lo, q_cal_hi = quantile_model.predict(calibration, model.baseline(calibration))
    q_calibrator = AsymmetricSplitConformal(alpha=.10).fit(
        calibration["observed_price"].to_numpy(), q_cal_lo, q_cal_hi
    )
    q_test_lo, q_test_hi = quantile_model.predict(test, model.baseline(test))
    q_lower, q_upper = q_calibrator.predict_interval(q_test_lo, q_test_hi)

    # Sequential rolling calibration on test: each test prediction uses only
    # labels observed before that prediction, never future test outcomes.
    rolling_result = rolling_normalized_conformal(
        test["observed_price"].to_numpy(), test_pred, test_scale,
        initial_window=max(30, min(100, len(test)//3)),
        calibration_window=max(30, min(250, len(test)//2)),
        alpha=.10
    ) if len(test) > 60 else {"status": "insufficient_test_rows_for_rolling"}
    issuer_result = {"status": "not_available"}
    group_parts = issuer_group_split(frame, seed=seed)
    if group_parts is not None:
        issuer_train, issuer_cal, issuer_test = group_parts
        issuer_model = HybridValuationModel().fit(
            issuer_train, issuer_train["observed_price"].to_numpy()
        )
        ic_pred, ic_scale = issuer_model.predict(issuer_cal)
        issuer_calibrator = NormalizedSplitConformal(.10).fit(
            issuer_cal["observed_price"].to_numpy(), ic_pred, ic_scale
        )
        it_pred, it_scale = issuer_model.predict(issuer_test)
        it_lo, it_hi = issuer_calibrator.predict_interval(it_pred, it_scale)
        issuer_result = {
            "status": "evaluated",
            "issuer_counts": {
                "train": int(issuer_train["issuer_id"].nunique()),
                "calibration": int(issuer_cal["issuer_id"].nunique()),
                "test": int(issuer_test["issuer_id"].nunique())
            },
            "pricing": regression_metrics(issuer_test["observed_price"], it_pred),
            "uncertainty": interval_metrics(issuer_test["observed_price"], it_lo, it_hi, .90)
        }
    # Controlled ablation: identical split, target, model family and seed;
    # only the financial risk feature block differs.
    base_only_model = HybridValuationModel(include_risk_features=False).fit(
        train, train["observed_price"].to_numpy()
    )
    base_only_pred, _ = base_only_model.predict(test)
    base_only_metrics = regression_metrics(test["observed_price"], base_only_pred)
    risk_enhanced_metrics = regression_metrics(test["observed_price"], test_pred)

    dcf_test_pred = model.baseline(test)
    hybrid_mae = risk_enhanced_metrics["mae"]
    dcf_mae = regression_metrics(test["observed_price"], dcf_test_pred)["mae"]
    result = {
        "data_notice": data_notice,
        "ingestion": ingestion_report,
        "rows": {"total": len(frame), "train": len(train), "calibration": len(calibration), "test": len(test)},
        "temporal_split_audit": split_audit,
        "evaluation_metric_uncertainty": block_bootstrap_metric_intervals(
            test["observed_price"].to_numpy(), test_pred, lower, upper,
            target_coverage=.90, replicates=500, seed=seed
        ),
        "execution_environment": {"python": platform.python_version(), "platform": platform.platform(),
                                  "numpy": np.__version__},
        "pricing": risk_enhanced_metrics,
        "feature_ablation": {
            "base_features_only": base_only_metrics,
            "base_plus_financial_risk": risk_enhanced_metrics,
            "mae_improvement_pct": float(
                (base_only_metrics["mae"] - risk_enhanced_metrics["mae"])
                / max(base_only_metrics["mae"], 1e-12) * 100.0
            ),
            "added_features": ["macaulay_duration", "modified_duration", "convexity", "dv01_per_100"]
        },
        "financial_baseline": regression_metrics(test["observed_price"], dcf_test_pred),
        "hybrid_vs_baseline_mae_change_pct": float((dcf_mae - hybrid_mae) / max(dcf_mae, 1e-12) * 100.0),
        "uncertainty": interval_metrics(test["observed_price"], lower, upper, .90),
        "asymmetric_quantile_uncertainty": {
            "metrics": interval_metrics(test["observed_price"], q_lower, q_upper, .90),
            "quantiles": [0.05, 0.95],
            "conformal_correction": q_calibrator.correction_,
            "calibration_sample_count": q_calibrator.n_calibration_
        },
        "rolling_uncertainty": rolling_result,
        "conformal": {"alpha": .10, "normalized_score_quantile": calibrator.quantile_,
                      "calibration_sample_count": calibrator.n_calibration_},
        "liquidity_diagnostics": coverage_by_liquidity(test, test["observed_price"].to_numpy(), lower, upper),
        "adversarial_stress": run_stress_suite(test, model, calibrator),
        "calibration_drift": calibration_drift_diagnostic(test["observed_price"].to_numpy(), lower, upper),
        "unseen_issuer_holdout": issuer_result
    }
    joblib.dump({"model": model, "calibrator": calibrator, "quantile_model": quantile_model,
                 "quantile_calibrator": q_calibrator, "metadata": {
                     "feature_schema": list(BASE_MODEL_FEATURES + RISK_FEATURES),
                     "training_start": train["observation_date"].min().isoformat(),
                     "training_end": train["observation_date"].max().isoformat(),
                     "calibration_end": calibration["observation_date"].max().isoformat(),
                     "model_version": "phase7-eval-audit-v1"}} , out/"valuation_bundle.joblib")
    pd = __import__("pandas")
    predictions = test[["bond_id", "observation_date", "observed_price"]].copy()
    predictions["predicted_price"] = test_pred
    predictions["lower_90"] = lower
    predictions["upper_90"] = upper
    predictions.to_csv(out/"test_predictions.csv", index=False)
    (out/"metrics.json").write_text(json.dumps(result, indent=2))
    return result
