"""Загрузка данных в data/raw/. Если файл уже есть — только проверка формы и хэша.

Источники по порядку: Kaggle (blastchar/telco-customer-churn, нужен kaggle API и токен),
затем публичное зеркало IBM на GitHub (тот же CSV; после перевода строк в CRLF совпадает
с Kaggle-файлом байт-в-байт), затем OpenML data_id=42178 (fetch_openml).
Запуск: python -m src.download_data
"""
from __future__ import annotations

import subprocess
import sys
import urllib.request

import pandas as pd

from src.config import EXPECTED_COLUMNS, EXPECTED_ROWS, RAW_PATH, file_sha256, load_raw


def _from_kaggle() -> bool:
    try:
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", "blastchar/telco-customer-churn",
             "-p", str(RAW_PATH.parent), "--unzip"],
            check=True,
        )
        return RAW_PATH.exists()
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"Kaggle недоступен: {e}")
        return False


IBM_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)


def _from_ibm_mirror() -> bool:
    try:
        with urllib.request.urlopen(IBM_URL, timeout=60) as resp:
            raw = resp.read()
    except OSError as e:
        print(f"Зеркало IBM недоступно: {e}")
        return False
    # исходный Kaggle-CSV записан с CRLF — приводим, чтобы SHA-256 совпал
    raw = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    RAW_PATH.write_bytes(raw)
    return True


def _from_openml() -> bool:
    from sklearn.datasets import fetch_openml

    try:
        ds = fetch_openml(data_id=42178, as_frame=True)
    except Exception as e:  # noqa: BLE001 — API OpenML периодически отдаёт не-JSON
        print(f"OpenML недоступен: {e}")
        return False
    df = ds.frame
    # приводим к виду исходного CSV (порядок столбцов как на Kaggle)
    df = df[[c for c in EXPECTED_COLUMNS if c in df.columns]].copy()
    # категориальные типы OpenML -> обычные значения, как в исходном CSV
    df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"].astype(str)).astype(int)
    df["tenure"] = pd.to_numeric(df["tenure"]).astype(int)
    for c in df.columns:
        if isinstance(df[c].dtype, pd.CategoricalDtype):
            df[c] = df[c].astype(str)
    df.to_csv(RAW_PATH, index=False)
    return True


def main() -> int:
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not RAW_PATH.exists():
        if not (_from_kaggle() or _from_ibm_mirror() or _from_openml()):
            print("ОШИБКА: ни один источник данных не доступен")
            return 1
    df = load_raw()
    ok = df.shape == (EXPECTED_ROWS, len(EXPECTED_COLUMNS))
    print(f"{RAW_PATH.name}: shape={df.shape}, sha256={file_sha256()}")
    if not ok:
        print(f"ОШИБКА: ожидалось ({EXPECTED_ROWS}, {len(EXPECTED_COLUMNS)})")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
