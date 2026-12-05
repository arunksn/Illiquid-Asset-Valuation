import numpy as np

from src.evaluation.stress import run_stress_suite, calibration_drift_diagnostic
from src.ingestion.synthetic import generate_synthetic_data
from src.models.hybrid import HybridValuationModel
from src.uncertainty.conformal import NormalizedSplitConformal


def _fitted():
    frame = generate_synthetic_data(600, seed=19)
    train, cal, test = frame.iloc[:360], frame.iloc[360:480], frame.iloc[480:]
    model = HybridValuationModel().fit(train, train.observed_price.to_numpy())
    cp, cs = model.predict(cal)
    calibrator = NormalizedSplitConformal(.1).fit(cal.observed_price.to_numpy(), cp, cs)
    return model, calibrator, test


def test_stress_suite_reports_finite_ordered_intervals_and_caveats():
    model, calibrator, test = _fitted()
    report = run_stress_suite(test, model, calibrator)
    assert len(report["scenarios"]) == 6
    assert all(s["finite_predictions"] and s["finite_intervals"] and s["ordered_intervals"]
               for s in report["scenarios"])
    assert all("not stressed-market ground truth" in s["interpretation"] for s in report["scenarios"])


def test_stress_suite_does_not_mutate_input():
    model, calibrator, test = _fitted()
    before = test.copy(deep=True)
    run_stress_suite(test, model, calibrator)
    assert test.equals(before)


def test_calibration_drift_reports_chronological_halves():
    y = np.array([1., 2., 3., 4., 5., 6.])
    lo, hi = y - .5, y + .5
    result = calibration_drift_diagnostic(y, lo, hi)
    assert result["first_half"]["coverage"] == 1.0
    assert result["second_half"]["coverage"] == 1.0
    assert result["coverage_change_second_minus_first"] == 0.0
