"""Аудит справедливости на тесте. «Одобрение» = клиент попал в список на удержание.

Для групп SeniorCitizen (0/1) и gender: доля отбора, TPR, FPR, PPV, DI, ΔTPR.
DI = sel(защищаемая группа) / sel(референсная); референс: SeniorCitizen=0, gender=Male.
Групповой порог: для защищаемой группы порог подбирается на ВАЛИДАЦИИ так, чтобы
сравнять TPR с референсной группой (equal opportunity), затем применяется к тесту.
Выход: reports/fairness.json, reports/fairness_tradeoff.png.
Запуск: python -m src.fairness
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.config import ID_COL, MODELS_DIR, REPORTS_DIR, SEED, load_clean

N_BOOT = 1000


def bootstrap_ci(df: pd.DataFrame, col: str, yhat: np.ndarray) -> dict:
    """95 % перцентильные ДИ для DI и ΔTPR (бутстреп по клиентам теста)."""
    rng = np.random.default_rng(SEED)
    ref, prot = GROUPS[col]
    y, g = df["y"].to_numpy(), df[col].to_numpy()
    di, dtpr = [], []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        yb, gb, hb = y[i], g[i], yhat[i]
        sr = hb[gb == ref].mean()
        sp = hb[gb == prot].mean()
        tr = hb[(gb == ref) & (yb == 1)].mean()
        tp = hb[(gb == prot) & (yb == 1)].mean()
        di.append(sp / sr)
        dtpr.append(tp - tr)
    pct = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731
    return {"DI_ci95": pct(di), "tpr_diff_ci95": pct(dtpr)}

GROUPS = {  # признак: (референсная группа, защищаемая группа)
    "SeniorCitizen": (0, 1),
    "gender": ("Male", "Female"),
}


def rates(y: np.ndarray, yhat: np.ndarray) -> dict:
    tp = int(((yhat == 1) & (y == 1)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())
    return {
        "n": len(y), "base_rate": float(y.mean()), "selected": int(yhat.sum()),
        "selection_rate": float(yhat.mean()),
        "tpr": tp / (tp + fn) if tp + fn else float("nan"),
        "fpr": fp / (fp + tn) if fp + tn else float("nan"),
        "ppv": tp / (tp + fp) if tp + fp else float("nan"),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def group_report(df: pd.DataFrame, col: str, yhat: np.ndarray) -> dict:
    ref, prot = GROUPS[col]
    y = df["y"].to_numpy()
    g = df[col].to_numpy()
    r_ref = rates(y[g == ref], yhat[g == ref])
    r_prot = rates(y[g == prot], yhat[g == prot])
    return {
        "reference": str(ref), "protected": str(prot),
        "groups": {str(ref): r_ref, str(prot): r_prot},
        "DI": r_prot["selection_rate"] / r_ref["selection_rate"],
        "tpr_diff": r_prot["tpr"] - r_ref["tpr"],
        "fpr_diff": r_prot["fpr"] - r_ref["fpr"],
        "ppv_diff": r_prot["ppv"] - r_ref["ppv"],
        "overall_f1": float(f1_score(y, yhat)),
        "overall_selected": int(yhat.sum()),
    }


def predict_with(df: pd.DataFrame, col: str, thr_ref: float, thr_prot: float) -> np.ndarray:
    _, prot = GROUPS[col]
    thr = np.where(df[col].to_numpy() == prot, thr_prot, thr_ref)
    return (df["p"].to_numpy() >= thr).astype(int)


def tpr_matching_threshold(val: pd.DataFrame, col: str, thr: float) -> float:
    """Порог защищаемой группы, при котором её TPR на валидации ближе всего к референсной."""
    ref, prot = GROUPS[col]
    v_ref, v_prot = val[val[col] == ref], val[val[col] == prot]
    target = ((v_ref.p >= thr) & (v_ref.y == 1)).sum() / (v_ref.y == 1).sum()
    grid = np.round(np.arange(0.05, 0.951, 0.005), 3)
    tprs = np.array([((v_prot.p >= t) & (v_prot.y == 1)).sum() / (v_prot.y == 1).sum()
                     for t in grid])
    return float(grid[np.argmin(np.abs(tprs - target))])


def main() -> None:
    meta = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    best = meta["best_model"]
    thr = float(meta["models"][best]["threshold"])
    raw = load_clean()[[ID_COL, *GROUPS]]

    def load(split: str) -> pd.DataFrame:
        d = pd.read_csv(REPORTS_DIR / f"predictions_{split}.csv")
        return d.rename(columns={f"p_{best}": "p"})[[ID_COL, "y", "p"]].merge(raw, on=ID_COL)

    val, test = load("val"), load("test")
    out = {"model": best, "threshold": thr, "note": "защищённые признаки в модель не входят",
           "single_threshold": {}, "group_threshold": {}, "tradeoff": {}}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, col in zip(axes, GROUPS, strict=True):
        yhat_base = predict_with(test, col, thr, thr)
        base = group_report(test, col, yhat_base)
        base.update(bootstrap_ci(test, col, yhat_base))
        out["single_threshold"][col] = base

        t_prot = tpr_matching_threshold(val, col, thr)
        yhat_adj = predict_with(test, col, thr, t_prot)
        adj = group_report(test, col, yhat_adj)
        adj.update(bootstrap_ci(test, col, yhat_adj))
        adj["threshold_protected"] = t_prot
        out["group_threshold"][col] = adj

        # компромисс: сдвигаем порог защищаемой группы, референсный фиксирован
        grid = np.round(np.arange(0.15, 0.651, 0.025), 3)
        rows = []
        for t in grid:
            r = group_report(test, col, predict_with(test, col, thr, t))
            rows.append({"thr_protected": float(t), "DI": r["DI"], "tpr_diff": r["tpr_diff"],
                         "fpr_diff": r["fpr_diff"], "f1": r["overall_f1"],
                         "selected": r["overall_selected"]})
        out["tradeoff"][col] = rows
        tr = pd.DataFrame(rows)
        ax.plot(tr.thr_protected, tr.DI, "o-", label="DI доли отбора")
        ax.plot(tr.thr_protected, tr.tpr_diff, "s-", label="ΔTPR (защ. − реф.)")
        ax.plot(tr.thr_protected, tr.f1, "^-", label="F1 в целом")
        ax.axhline(0.8, color="grey", ls=":", lw=1)
        ax.axhline(1.25, color="grey", ls=":", lw=1)
        ax.axhline(0, color="black", lw=0.5)
        ax.axvline(thr, color="red", ls="--", lw=1, label=f"общий порог {thr:.3f}")
        ax.set_title(f"{col}: защищаемая группа = {GROUPS[col][1]}")
        ax.set_xlabel("Порог защищаемой группы (тест)")
        ax.legend(fontsize=8)

        print(f"\n{col}: общий порог {thr:.3f}")
        for name, rep in (("один порог", base), (f"групповой ({t_prot:.3f})", adj)):
            gp = rep["groups"]
            print(f"  {name}: " + "; ".join(
                f"{k}: sel={v['selection_rate']:.3f} TPR={v['tpr']:.3f} FPR={v['fpr']:.3f} "
                f"PPV={v['ppv']:.3f}" for k, v in gp.items())
                  + f" | DI={rep['DI']:.3f} {np.round(rep['DI_ci95'], 3).tolist()} "
                    f"ΔTPR={rep['tpr_diff']:+.3f} {np.round(rep['tpr_diff_ci95'], 3).tolist()} "
                    f"F1={rep['overall_f1']:.4f} отобрано={rep['overall_selected']}")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "fairness_tradeoff.png", dpi=130)
    (REPORTS_DIR / "fairness.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
