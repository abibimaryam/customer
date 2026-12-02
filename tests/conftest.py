import pytest
from fastapi.testclient import TestClient

from service.app import app

VALID = {
    "customerID": "7590-VHVEG", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
    "Dependents": "No", "tenure": 1, "PhoneService": "No",
    "MultipleLines": "No phone service", "InternetService": "DSL", "OnlineSecurity": "No",
    "OnlineBackup": "Yes", "DeviceProtection": "No", "TechSupport": "No",
    "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Month-to-month",
    "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85, "TotalCharges": 29.85,
}


@pytest.fixture
def valid() -> dict:
    return dict(VALID)


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:  # with -> срабатывает lifespan, модель загружается
        yield c
