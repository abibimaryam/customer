"""Проверка данных: схема и типы, пропуски, диапазоны, категории, дубликаты.

Проверки прогоняются дважды: на сырых данных (находим проблемы) и после clean()
(всё должно пройти, иначе код возврата 1). Отчёт: reports/data_checks.json.
Запуск: python -m src.data_checks
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from src.config import (
    CATEGORIES,
    EXPECTED_COLUMNS,
    EXPECTED_ROWS,
    ID_COL,
    NUMERIC,
    RAW_PATH,
    REPORTS_DIR,
    TARGET,
    clean,
    file_sha256,
    load_raw,
)

NUMERIC_EXPECTED = ["SeniorCitizen", *NUMERIC]
RANGES = {  # (имя, условие, описание)
    "tenure": (lambda s: s >= 0, "tenure >= 0"),
    "MonthlyCharges": (lambda s: s > 0, "MonthlyCharges > 0"),
    "TotalCharges": (lambda s: s >= 0, "TotalCharges >= 0"),
}


def _check(name: str, passed: bool, **details) -> dict:
    return {"check": name, "passed": bool(passed), **details}


def run_checks(df: pd.DataFrame) -> list[dict]:
    res: list[dict] = []

    # 1. Схема
    res.append(_check("row_count", len(df) == EXPECTED_ROWS,
                      expected=EXPECTED_ROWS, actual=len(df)))
    res.append(_check("columns", list(df.columns) == EXPECTED_COLUMNS,
                      missing=sorted(set(EXPECTED_COLUMNS) - set(df.columns)),
                      extra=sorted(set(df.columns) - set(EXPECTED_COLUMNS))))

    # 2. Типы
    for col in NUMERIC_EXPECTED:
        is_num = pd.api.types.is_numeric_dtype(df[col])
        det = {"dtype": str(df[col].dtype)}
        if not is_num:
            coerced = pd.to_numeric(df[col], errors="coerce")
            bad = coerced.isna() & df[col].notna()
            det.update(
                non_numeric_count=int(bad.sum()),
                non_numeric_values=sorted({repr(v) for v in df.loc[bad, col]}),
                tenure_of_non_numeric=sorted(df.loc[bad, "tenure"].unique().tolist()),
                customer_ids=df.loc[bad, ID_COL].tolist(),
            )
        res.append(_check(f"dtype_numeric:{col}", is_num, **det))

    # 3. Пропуски: NaN и строки из одних пробелов
    na = df.isna().sum()
    blank = {c: int(df[c].astype(str).str.strip().eq("").sum())
             for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])}
    na_total = {c: int(na[c]) + blank.get(c, 0) for c in df.columns}
    res.append(_check("missing_values", sum(na_total.values()) == 0,
                      nan=int(na.sum()), blank_strings=sum(blank.values()),
                      by_column={c: v for c, v in na_total.items() if v}))

    # 4. Диапазоны (непарсящиеся значения считаем нарушением)
    for col, (cond, desc) in RANGES.items():
        s = pd.to_numeric(df[col], errors="coerce")
        viol = int((~cond(s.dropna())).sum())
        unparsed = int(s.isna().sum())
        res.append(_check(f"range:{col}", viol == 0 and unparsed == 0, rule=desc,
                          violations=viol, unparsed=unparsed,
                          min=float(s.min()), max=float(s.max())))

    # 5. Допустимые значения категорий
    for col, allowed in CATEGORIES.items():
        bad = sorted(map(str, set(df[col].dropna().unique()) - set(allowed)))
        res.append(_check(f"categories:{col}", not bad, allowed=list(map(str, allowed)),
                          unexpected=bad))

    # 6. Дубликаты
    dup_id = int(df[ID_COL].duplicated().sum())
    res.append(_check("duplicates:customerID", dup_id == 0, count=dup_id))
    dup_rows = int(df.drop(columns=ID_COL).duplicated().sum())
    # совпадение признаков у разных клиентов не ошибка — только информация
    res.append(_check("info:duplicate_feature_rows", True, count=dup_rows))

    # 7. Баланс классов (информация)
    vc = df[TARGET].value_counts()
    res.append(_check("info:target_balance", True,
                      counts={str(k): int(v) for k, v in vc.items()},
                      positive_rate=round(float((df[TARGET] == "Yes").mean()), 4)))
    return res


def main() -> int:
    REPORTS_DIR.mkdir(exist_ok=True)
    raw = load_raw()
    raw_res = run_checks(raw)
    cleaned = clean(raw)
    clean_res = run_checks(cleaned)

    report = {
        "file": RAW_PATH.name,
        "sha256": file_sha256(),
        "shape": list(raw.shape),
        "raw": {"all_passed": all(r["passed"] for r in raw_res), "checks": raw_res},
        "cleaning_actions": [
            "TotalCharges: pd.to_numeric(errors='coerce'); пустые строки только при "
            "tenure=0 -> заменены на 0.0 (начислений ещё не было)",
        ],
        "clean": {"all_passed": all(r["passed"] for r in clean_res), "checks": clean_res},
    }
    out = REPORTS_DIR / "data_checks.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for stage in ("raw", "clean"):
        failed = [r["check"] for r in report[stage]["checks"] if not r["passed"]]
        print(f"[{stage}] провалено: {failed or 'нет'}")
    print(f"Отчёт: {out}")
    return 0 if report["clean"]["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
