"""Pydantic-схемы сервиса. Неверный тип, диапазон или значение категории -> 422."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

YesNo = Literal["Yes", "No"]
InetOpt = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customerID: str | None = Field(None, max_length=64, description="Не используется моделью")
    gender: Literal["Female", "Male"] = Field(
        description="Только для аудита справедливости, в модель не подаётся")
    SeniorCitizen: Literal[0, 1] = Field(
        description="Только для аудита справедливости, в модель не подаётся")
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120, description="Месяцев с компанией")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InetOpt
    OnlineBackup: InetOpt
    DeviceProtection: InetOpt
    TechSupport: InetOpt
    StreamingTV: InetOpt
    StreamingMovies: InetOpt
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Bank transfer (automatic)", "Credit card (automatic)",
        "Electronic check", "Mailed check",
    ]
    MonthlyCharges: float = Field(gt=0, le=1000)
    TotalCharges: float = Field(ge=0, le=1_000_000)


class Prediction(BaseModel):
    customerID: str | None
    churn_probability: float
    retain_offer: bool = Field(description="Включить клиента в список на удержание")
    threshold: float
    model: str
    model_version: str


class Health(BaseModel):
    status: str
    model: str
    model_version: str
    data_sha256: str
