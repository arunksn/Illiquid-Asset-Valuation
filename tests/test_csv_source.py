import pytest
from src.ingestion.csv_source import load_observations

def test_csv_loader_rejects_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_observations(tmp_path/"missing.csv")
