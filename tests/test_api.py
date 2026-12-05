from fastapi.testclient import TestClient
from src.api.app import app

def test_health_endpoint():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert "model_loaded" in response.json()

def test_valuation_endpoint_when_artifact_exists():
    client = TestClient(app)
    health = client.get("/health").json()
    if not health["model_loaded"]:
        return
    payload = {
        "bond_id": "API-TEST-001",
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
    response = client.post("/v1/valuation", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["lower_90"] <= body["estimated_price"] <= body["upper_90"]
    assert body["confidence_status"].startswith("demo_split_conformal")
