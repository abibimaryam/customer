"""Оценка на тесте: F1/precision/recall/PR-AUC/ROC-AUC, бутстреп-ДИ для F1,
ECE (10 бинов), график калибровки, парный бутстреп лучшая модель vs baseline.

Пороги берутся из models/metadata.json (подобраны на валидации).
Выход: reports/metrics.json, reports/metrics_table.md, reports/calibration.png.
Запуск: python -m src.evaluate
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import MODELS_DIR, REPORTS_DIR, SEED  # noqa: E402

N_BOOT = 2000
N_BINS = 10


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS) -> float:
    """ECE = Σ_b (n_b/N)·|mean(y)_b − mean(p)_b|, равные по ширине бины на [0, 1]."""
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def point_metrics(y, p, thr) -> dict:
    yhat = (p >= thr).astype(int)
    return {
        "threshold": float(thr),
        "f1": float(f1_score(y, yhat, zero_division=0)),
        "precision": float(precision_score(y, yhat, zero_division=0)),
        "recall": float(recall_score(y, yhat, zero_division=0)),
        "accuracy": float(accuracy_score(y, yhat)),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "ece": ece(y, p),
        "selected_share": float(yhat.mean()),
        "tp": int(((yhat == 1) & (y == 1)).sum()),
        "fp": int(((yhat == 1) & (y == 0)).sum()),
        "fn": int(((yhat == 0) & (y == 1)).sum()),
        "tn": int(((yhat == 0) & (y == 0)).sum()),
    }


def f1_fast(y, yhat) -> float:
    tp = np.sum((yhat == 1) & (y == 1))
    denom = np.sum(yhat == 1) + np.sum(y == 1)
    return 0.0 if denom == 0 else 2 * tp / denom


def bootstrap_f1(y, yhats: dict[str, np.ndarray], n_boot=N_BOOT, seed=SEED):
    """Один и тот же набор индексов для всех моделей -> подходит и для парных сравнений."""
    rng = np.random.default_rng(seed)
    n = len(y)
    out = {k: np.empty(n_boot) for k in yhats}
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        for k, yh in yhats.items():
            out[k][b] = f1_fast(y[idx], yh[idx])
    return out


def ci(a: np.ndarray) -> list[float]:
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def main() -> None:
    meta = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    df = pd.read_csv(REPORTS_DIR / "predictions_test.csv")
    y = df["y"].to_numpy()
    names = list(meta["models"])
    best = meta["best_model"]

    res, yhats = {}, {}
    for n in names:
        p = df[f"p_{n}"].to_numpy()
        thr = meta["models"][n]["threshold"]
        res[n] = point_metrics(y, p, thr)
        yhats[n] = (p >= thr).astype(int)

    boots = bootstrap_f1(y, yhats)
    for n in names:
        res[n]["f1_ci95"] = ci(boots[n])

    paired = {}
    for other in [m for m in names if m != best]:
        d = boots[best] - boots[other]
        paired[f"{best}_minus_{other}"] = {
            "f1_diff": res[best]["f1"] - res[other]["f1"],
            "ci95": ci(d),
            "share_diff_le_0": float((d <= 0).mean()),
            "significant": bool(ci(d)[0] > 0),
        }

    out = {
        "test_size": int(len(y)),
        "test_positives": int(y.sum()),
        "n_boot": N_BOOT,
        "best_model": best,
        "models": res,
        "paired_bootstrap_f1": paired,
    }
    (REPORTS_DIR / "metrics.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["| Модель | Порог | F1 | 95% ДИ F1 | Precision | Recall | PR-AUC | ROC-AUC | ECE |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        r = res[n]
        lines.append(
            f"| {n} | {r['threshold']:.3f} | {r['f1']:.3f} | [{r['f1_ci95'][0]:.3f}; "
            f"{r['f1_ci95'][1]:.3f}] | {r['precision']:.3f} | {r['recall']:.3f} | "
            f"{r['pr_auc']:.3f} | {r['roc_auc']:.3f} | {r['ece']:.3f} |")
    lines += ["", "| Парное сравнение (F1) | Разница | 95% ДИ | Доля Δ≤0 | Значимо |",
              "|---|---|---|---|---|"]
    for k, v in paired.items():
        lines.append(f"| {k} | {v['f1_diff']:.3f} | [{v['ci95'][0]:.3f}; {v['ci95'][1]:.3f}] "
                     f"| {v['share_diff_le_0']:.4f} | {'да' if v['significant'] else 'нет'} |")
    table = "\n".join(lines)
    (REPORTS_DIR / "metrics_table.md").write_text(table + "\n", encoding="utf-8")
    print(table)

    # График калибровки
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(6, 7), height_ratios=[3, 1], sharex=True)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="идеальная калибровка")
    edges = np.linspace(0, 1, N_BINS + 1)
    for n in [m for m in names if m != "dummy"]:
        p = df[f"p_{n}"].to_numpy()
        b = np.minimum((p * N_BINS).astype(int), N_BINS - 1)
        xs = [p[b == i].mean() for i in range(N_BINS) if (b == i).any()]
        ys = [y[b == i].mean() for i in range(N_BINS) if (b == i).any()]
        ax.plot(xs, ys, "o-", label=f"{n} (ECE={res[n]['ece']:.3f})")
        axh.hist(p, bins=edges, alpha=0.5, label=n)
    ax.set_ylabel("Доля ушедших в бине")
    ax.set_title("Калибровка на тесте (10 бинов)")
    ax.legend()
    axh.set_xlabel("Предсказанная вероятность ухода")
    axh.set_ylabel("Клиентов")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "calibration.png", dpi=130)
    print(f"Сохранено: {REPORTS_DIR / 'metrics.json'}, calibration.png")


if __name__ == "__main__":
    main()
