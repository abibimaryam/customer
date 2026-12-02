"""Мониторинг дрейфа: PSI по MonthlyCharges, tenure и скорам модели.

Границы бинов — квантили train (10 бинов; совпадающие квантили схлопываются).
PSI = Σ (q_i − e_i)·ln(q_i / e_i), доли < 1e-4 заменяются на 1e-4.
Статус: < 0,1 стабильно, 0,1–0,25 предупреждение, > 0,25 тревога.
Запуск: python -m monitoring.psi   -> reports/psi.json
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src.config import FEATURES, ID_COL, MODELS_DIR, REPORTS_DIR, SEED, SPLIT_PATH, load_clean

EPS = 1e-4
WARN, ALERT = 0.1, 0.25


def quantile_edges(train: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Внутренние границы бинов по квантилям train."""
    qs = np.quantile(train, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.unique(qs)


def shares(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(edges, x, side="right")
    return np.bincount(idx, minlength=len(edges) + 1) / len(x)


def psi_from_shares(e: np.ndarray, q: np.ndarray) -> float:
    e = np.clip(np.asarray(e, float), EPS, None)
    q = np.clip(np.asarray(q, float), EPS, None)
    return float(np.sum((q - e) * np.log(q / e)))


def psi(train: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    edges = quantile_edges(train, n_bins)
    return psi_from_shares(shares(train, edges), shares(actual, edges))


def status(v: float) -> str:
    return "стабильно" if v < WARN else ("предупреждение" if v <= ALERT else "тревога")


def main() -> None:
    df = load_clean()
    split = pd.read_csv(SPLIT_PATH)
    df = df.merge(split, on=ID_COL)
    meta = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(MODELS_DIR / f"{meta['best_model']}.joblib")

    def score(d: pd.DataFrame) -> np.ndarray:
        return model.predict_proba(d[FEATURES])[:, 1]

    train = df[df.split == "train"]
    test = df[df.split == "test"]
    rng = np.random.default_rng(SEED)

    # Сценарии «текущих» данных
    price_up = test.copy()
    price_up["MonthlyCharges"] *= 1.15
    price_up["TotalCharges"] *= 1.15
    w = np.where(test["tenure"] < 12, 4.0, 1.0)
    new_clients = test.iloc[rng.choice(len(test), size=len(test), p=w / w.sum())]
    scenarios = {
        "val": df[df.split == "val"],
        "test": test,
        "drift: тарифы +15%": price_up,
        "drift: приток новых клиентов (tenure<12 ×4)": new_clients,
    }

    ref = {"MonthlyCharges": train["MonthlyCharges"].to_numpy(),
           "tenure": train["tenure"].to_numpy(), "score": score(train)}
    out = {"reference": "train", "n_bins": 10, "thresholds": {"warn": WARN, "alert": ALERT},
           "edges": {k: quantile_edges(v).round(4).tolist() for k, v in ref.items()},
           "scenarios": {}}
    print(f"{'сценарий':45s} {'MonthlyCharges':>16s} {'tenure':>16s} {'score':>16s}")
    for name, d in scenarios.items():
        cur = {"MonthlyCharges": d["MonthlyCharges"].to_numpy(),
               "tenure": d["tenure"].to_numpy(), "score": score(d)}
        res = {k: {"psi": round(psi(ref[k], cur[k]), 4)} for k in ref}
        for r in res.values():
            r["status"] = status(r["psi"])
        out["scenarios"][name] = res
        print(f"{name:45s} " + " ".join(
            f"{res[k]['psi']:>7.4f} {res[k]['status'][:8]:>8s}" for k in ref))
    (REPORTS_DIR / "psi.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
