"""FastAPI-сервис прогноза оттока. Модель загружается один раз при старте.

Запуск: uvicorn service.app:app --port 8000 [--workers N]
Веб-интерфейс: http://127.0.0.1:8000/
Каталог модели можно переопределить переменной окружения MODEL_DIR.
"""
from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse

from service.schemas import Customer, Health, Prediction
from src.config import FEATURES, MODELS_DIR

STATE: dict = {}
INDEX_HTML = Path(__file__).parent / "static" / "index.html"


def load_model(model_dir: Path) -> None:
    meta = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    name = meta["best_model"]
    STATE.update(
        model=joblib.load(model_dir / f"{name}.joblib"),
        name=name,
        threshold=float(meta["models"][name]["threshold"]),
        version=meta["model_version"],
        data_sha256=meta["data_sha256"],
    )


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_model(Path(os.environ.get("MODEL_DIR", MODELS_DIR)))
    yield
    STATE.clear()


app = FastAPI(title="Telco churn", version="1.0.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Веб-интерфейс: анкета клиента -> POST /predict."""
    return FileResponse(INDEX_HTML)


@app.get("/health", response_model=Health)
def health() -> Health:
    return Health(status="ok" if "model" in STATE else "not_loaded",
                  model=STATE.get("name", ""), model_version=STATE.get("version", ""),
                  data_sha256=STATE.get("data_sha256", ""))


@app.post("/predict", response_model=Prediction)
def predict(c: Customer) -> Prediction:
    X = pd.DataFrame([c.model_dump()])[FEATURES]
    p = float(STATE["model"].predict_proba(X)[0, 1])
    return Prediction(customerID=c.customerID, churn_probability=round(p, 6),
                      retain_offer=p >= STATE["threshold"], threshold=STATE["threshold"],
                      model=STATE["name"], model_version=STATE["version"])
