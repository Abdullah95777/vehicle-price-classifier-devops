"""API smoke tests run in CI (pytest)."""
from app import app

client = app.test_client()


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json["status"] == "ok"
    assert r.json["classes"] == ["Budget", "Mid-Range", "Premium", "Luxury"]


def test_predict_returns_segment():
    r = client.post("/api/predict", json={"year": 2018, "odometer": 35000, "manufacturer": "bmw",
                                          "condition": "excellent", "fuel": "gas", "type": "sedan",
                                          "transmission": "automatic", "title_status": "clean"})
    assert r.status_code == 200
    assert r.json["segment"] in ["Budget", "Mid-Range", "Premium", "Luxury"]
    assert abs(sum(r.json["probabilities"].values()) - 1) < 1e-3


def test_old_high_mileage_is_cheaper_than_new():
    old = client.post("/api/predict", json={"year": 2002, "odometer": 220000}).json
    new = client.post("/api/predict", json={"year": 2020, "odometer": 10000, "type": "pickup"}).json
    assert old["probabilities"]["Budget"] > new["probabilities"]["Budget"]


def test_bad_input_rejected():
    assert client.post("/api/predict", json={"odometer": 1000}).status_code == 400
    assert client.post("/api/predict", data="x").status_code == 400


def test_metrics():
    r = client.get("/api/metrics")
    assert r.status_code == 200 and "XGBoost" in r.json["models"]
