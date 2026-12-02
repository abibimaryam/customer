import pytest
from pydantic import ValidationError

from service.schemas import Customer


def test_valid(valid):
    assert Customer(**valid).tenure == 1


@pytest.mark.parametrize("field,value", [
    ("tenure", -1),
    ("tenure", "abc"),
    ("MonthlyCharges", 0),
    ("TotalCharges", -5),
    ("Contract", "Weekly"),
    ("SeniorCitizen", 2),
    ("gender", "Unknown"),
    ("InternetService", "5G"),
])
def test_invalid_values(valid, field, value):
    valid[field] = value
    with pytest.raises(ValidationError):
        Customer(**valid)


def test_missing_field(valid):
    del valid["Contract"]
    with pytest.raises(ValidationError):
        Customer(**valid)


def test_extra_field_forbidden(valid):
    valid["Churn"] = "Yes"  # утечка цели в запросе недопустима
    with pytest.raises(ValidationError):
        Customer(**valid)
