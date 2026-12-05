from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from src.api.schemas import ValuationRequest, ValuationResponse

app = FastAPI(title="Illiquid Asset Valuation API", version="0.1.0",
              description="Hybrid fixed-income valuation with normalized split-conformal intervals.")
BUNDLE_PATH = Path("artifacts/valuation_bundle.joblib")

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": BUNDLE_PATH.exists()}

@app.post("/v1/valuation", response_model=ValuationResponse)
def valuation(request: ValuationRequest):
    if not BUNDLE_PATH.exists():
        raise HTTPException(status_code=503, detail="Model artifact not found. Run `make run` first.")
    bundle = joblib.load(BUNDLE_PATH)
    model, calibrator = bundle["model"], bundle["calibrator"]
    row = request.model_dump()
    bond_id, valuation_date = row.pop("bond_id"), row.pop("valuation_date")
    frame = pd.DataFrame([{**row, "bond_id": bond_id, "observation_date": str(valuation_date),
                           "observed_price": 100.0}])
    try:
        point, scale = model.predict(frame)
        lower, upper = calibrator.predict_interval(point, scale)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Valuation failed: {exc}")
    return ValuationResponse(
        bond_id=bond_id, valuation_date=valuation_date,
        estimated_price=round(float(point[0]), 4),
        lower_90=round(float(lower[0]), 4), upper_90=round(float(upper[0]), 4),
        uncertainty_scale=round(float(scale[0]), 6),
        calibration_quantile=round(float(calibrator.quantile_), 6),
        model_version="hybrid-hgb-conformal-v0.1",
        confidence_status="demo_split_conformal_calibrated_not_a_market_guarantee"
    )
