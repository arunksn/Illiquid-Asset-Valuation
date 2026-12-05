from src.pipeline import run_pipeline

def test_pipeline_writes_artifacts(tmp_path):
    result = run_pipeline(rows=400, output=tmp_path)
    assert result["rows"]["total"] == 400
    assert (tmp_path/"valuation_bundle.joblib").exists()
    assert (tmp_path/"metrics.json").exists()
    assert result["uncertainty"]["mean_interval_width"] >= 0
