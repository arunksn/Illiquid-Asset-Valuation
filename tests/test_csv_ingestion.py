import pandas as pd
import pytest
from src.ingestion.synthetic import generate_synthetic_data
from src.ingestion.csv_source import load_observations_with_rejections, load_observations, IngestionError

def test_csv_ingestion_accepts_valid_rows_and_rejects_bad_rows(tmp_path):
    frame = generate_synthetic_data(300).iloc[:4].copy()
    bad = frame.iloc[[1]].copy()
    bad["face_value"] = -100
    duplicate = frame.iloc[[0]].copy()
    mixed = pd.concat([frame.iloc[[0]], bad, duplicate, frame.iloc[[2]], frame.iloc[[3]]], ignore_index=True)
    path = tmp_path / "observations.csv"
    mixed.to_csv(path, index=False)

    accepted, rejected, report = load_observations_with_rejections(path)
    assert len(accepted) == 3
    assert len(rejected) == 2
    assert report["source_rows"] == 5
    assert report["accepted_rows"] == 3
    assert report["rejected_rows"] == 2
    assert rejected["source_line"].tolist() == [3, 4]
    assert rejected["rejection_reason"].str.len().gt(0).all()

def test_strict_loader_fails_if_any_row_rejected(tmp_path):
    frame = generate_synthetic_data(300).iloc[:2].copy()
    frame.loc[1, "observed_price"] = -1
    path = tmp_path / "bad.csv"
    frame.to_csv(path, index=False)
    with pytest.raises(IngestionError):
        load_observations(path)

def test_missing_csv_columns_fail_fast(tmp_path):
    path = tmp_path / "missing.csv"
    pd.DataFrame({"bond_id": ["X"]}).to_csv(path, index=False)
    with pytest.raises(IngestionError, match="Missing required CSV columns"):
        load_observations_with_rejections(path)
