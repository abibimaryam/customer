"""Общие константы проекта: пути, seed, схема данных."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
SPLIT_PATH = PROCESSED_DIR / "split.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

SEED = 42
TARGET = "Churn"
ID_COL = "customerID"

EXPECTED_ROWS = 7043
EXPECTED_COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges", "Churn",
]

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]

_YN = ["No", "Yes"]
_INET = ["No", "Yes", "No internet service"]
CATEGORIES: dict[str, list] = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": [0, 1],
    "Partner": _YN,
    "Dependents": _YN,
    "PhoneService": _YN,
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": _INET,
    "OnlineBackup": _INET,
    "DeviceProtection": _INET,
    "TechSupport": _INET,
    "StreamingTV": _INET,
    "StreamingMovies": _INET,
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": _YN,
    "PaymentMethod": [
        "Bank transfer (automatic)", "Credit card (automatic)",
        "Electronic check", "Mailed check",
    ],
    "Churn": _YN,
}

# Защищённые признаки: в модель НЕ входят, используются только для аудита справедливости.
PROTECTED = ["gender", "SeniorCitizen"]
USE_PROTECTED_IN_MODEL = False

# Ворота качества (требования R4, R5 из docs/charter.md) — проверяются в CI.
QUALITY_GATES = {"f1_min": 0.58, "recall_min": 0.70, "ece_max": 0.05}

CAT_FEATURES = [
    c for c in CATEGORIES
    if c != TARGET and (USE_PROTECTED_IN_MODEL or c not in PROTECTED)
]
NUM_FEATURES = NUMERIC
FEATURES = CAT_FEATURES + NUM_FEATURES


def file_sha256(path: Path = RAW_PATH) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Сырые данные как есть, без исправлений."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Исправления, обоснованные проверками в data_checks.py.

    TotalCharges: строка с пробелами у клиентов с tenure=0 -> 0.0
    (клиент ещё не прожил ни одного расчётного периода, начислений нет).
    Любой другой непарсящийся TotalCharges — ошибка, а не тихое исправление.
    """
    df = df.copy()
    total = pd.to_numeric(df["TotalCharges"], errors="coerce")
    bad = total.isna()
    if (df.loc[bad, "tenure"] != 0).any():
        raise ValueError("TotalCharges не парсится у клиентов с tenure > 0")
    df["TotalCharges"] = total.fillna(0.0).astype(float)
    df["tenure"] = df["tenure"].astype(int)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    df["MonthlyCharges"] = df["MonthlyCharges"].astype(float)
    return df


def load_clean() -> pd.DataFrame:
    return clean(load_raw())
