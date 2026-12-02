"""Загрузка данных в data/raw/. Если файл уже есть — только проверка формы и хэша.

Источники по порядку: Kaggle (blastchar/telco-customer-churn, нужен kaggle API и токен),
затем OpenML data_id=42178 (fetch_openml).
Запуск: python -m src.download_data
"""
from __future__ import annotations

import subprocess
import sys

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


def _from_openml() -> bool:
    from sklearn.datasets import fetch_openml

    ds = fetch_openml(data_id=42178, as_frame=True)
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
        if not _from_kaggle():
            print("Пробую OpenML data_id=42178")
            _from_openml()
    df = load_raw()
    ok = df.shape == (EXPECTED_ROWS, len(EXPECTED_COLUMNS))
    print(f"{RAW_PATH.name}: shape={df.shape}, sha256={file_sha256()}")
    if not ok:
        print(f"ОШИБКА: ожидалось ({EXPECTED_ROWS}, {len(EXPECTED_COLUMNS)})")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
