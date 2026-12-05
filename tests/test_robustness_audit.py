import numpy as np
import pandas as pd
import pytest

from src.evaluation.robustness import temporal_split_audit, block_bootstrap_metric_intervals


def _part(start, n):
    return pd.DataFrame({"observation_date": pd.date_range(start, periods=n, freq="D")})


def test_temporal_split_audit_accepts_strict_ordered_partitions():
    report = temporal_split_audit(_part("2024-01-01", 10),
                                  _part("2024-01-11", 5),
                                  _part("2024-01-16", 5))
    assert report["passed"] is True
    assert report["partitions"]["train"]["rows"] == 10


def test_temporal_split_audit_rejects_overlapping_date_ranges():
    with pytest.raises(ValueError, match="strictly disjoint"):
        temporal_split_audit(_part("2024-01-01", 10),
                             _part("2024-01-10", 5),
                             _part("2024-01-16", 5))


def test_temporal_split_audit_rejects_unsorted_partition():
    bad = _part("2024-01-01", 10).iloc[::-1]
    with pytest.raises(ValueError, match="chronologically ordered"):
        temporal_split_audit(bad, _part("2024-01-11", 5), _part("2024-01-16", 5))


def test_block_bootstrap_is_reproducible_and_reports_metric_intervals():
    y = np.linspace(90, 110, 80)
    pred = y + np.sin(np.arange(80))
    lo, hi = pred - 2, pred + 2
    a = block_bootstrap_metric_intervals(y, pred, lo, hi, replicates=100, seed=7)
    b = block_bootstrap_metric_intervals(y, pred, lo, hi, replicates=100, seed=7)
    assert a == b
    assert set(a["metrics"]) == {"mae", "rmse", "coverage", "mean_interval_width"}
    assert a["metrics"]["mae"]["ci_95"][0] <= a["metrics"]["mae"]["estimate"] <= a["metrics"]["mae"]["ci_95"][1]


def test_block_bootstrap_rejects_invalid_intervals():
    y = np.arange(12, dtype=float)
    with pytest.raises(ValueError, match="lower bounds"):
        block_bootstrap_metric_intervals(y, y, y + 1, y)
