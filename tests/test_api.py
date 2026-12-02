import json

from src.config import MODELS_DIR


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    meta = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    assert body["status"] == "ok"
    assert body["model_version"] == meta["model_version"]
    assert body["data_sha256"] == meta["data_sha256"]


def test_predict_ok(client, valid):
    r = client.post("/predict", json=valid)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["retain_offer"] == (body["churn_probability"] >= body["threshold"])
    assert body["customerID"] == valid["customerID"]


def test_predict_risky_vs_loyal(client, valid):
    """Санити-проверка направления: новый клиент на помесячном контракте с fiber
    рискованнее, чем давний клиент с двухлетним контрактом."""
    risky = valid | {"tenure": 1, "Contract": "Month-to-month", "InternetService": "Fiber optic",
                     "MonthlyCharges": 95.0, "TotalCharges": 95.0}
    loyal = valid | {"tenure": 70, "Contract": "Two year", "PaymentMethod": "Mailed check",
                     "MonthlyCharges": 25.0, "TotalCharges": 1750.0}
    p_r = client.post("/predict", json=risky).json()["churn_probability"]
    p_l = client.post("/predict", json=loyal).json()["churn_probability"]
    assert p_r > p_l


def test_predict_422(client, valid):
    valid["tenure"] = -3
    r = client.post("/predict", json=valid)
    assert r.status_code == 422


def test_predict_422_missing(client, valid):
    del valid["MonthlyCharges"]
    assert client.post("/predict", json=valid).status_code == 422


def test_protected_not_used(client, valid):
    """Пол и SeniorCitizen в модель не подаются -> прогноз не меняется."""
    a = client.post("/predict", json=valid | {"gender": "Female", "SeniorCitizen": 0}).json()
    b = client.post("/predict", json=valid | {"gender": "Male", "SeniorCitizen": 1}).json()
    assert a["churn_probability"] == b["churn_probability"]


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "/predict" in r.text
