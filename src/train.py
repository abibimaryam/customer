"""Обучение: стратифицированное разбиение 60/20/20, три модели, подбор
гиперпараметров и порога только на валидации.

Выход: models/*.joblib, models/metadata.json, data/processed/split.csv,
reports/predictions_{val,test}.csv.
Запуск: python -m src.train
"""
from __future__ import annotations

import json
from itertools import product

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import (
    CAT_FEATURES,
    FEATURES,
    ID_COL,
    MODELS_DIR,
    NUM_FEATURES,
    PROCESSED_DIR,
    REPORTS_DIR,
    SEED,
    SPLIT_PATH,
    TARGET,
    file_sha256,
    load_clean,
)

MODEL_VERSION = "1.0.0"


def split(df: pd.DataFrame):
    y = (df[TARGET] == "Yes").astype(int)
    tr_val, test = train_test_split(df.index, test_size=0.20, stratify=y, random_state=SEED)
    train, val = train_test_split(tr_val, test_size=0.25, stratify=y[tr_val],
                                  random_state=SEED)  # 0.25*0.8 = 0.2
    return train, val, test


def make_logreg(C: float) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES),
        ("num", StandardScaler(), NUM_FEATURES),
    ])
    return Pipeline([("pre", pre),
                     ("clf", LogisticRegression(C=C, max_iter=5000, random_state=SEED))])


def make_hgb(lr: float, leaves: int, iters: int) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
         CAT_FEATURES),
        ("num", "passthrough", NUM_FEATURES),
    ])
    clf = HistGradientBoostingClassifier(
        learning_rate=lr, max_leaf_nodes=leaves, max_iter=iters, min_samples_leaf=20,
        l2_regularization=1.0, categorical_features=list(range(len(CAT_FEATURES))),
        early_stopping=False, random_state=SEED,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


GRIDS = {
    "logreg": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "hgb": [{"lr": lr, "leaves": lv, "iters": it}
            for lr, lv, it in product((0.03, 0.1), (8, 16, 31), (100, 300))],
}
FACTORIES = {"logreg": make_logreg, "hgb": make_hgb}


def best_threshold(y, p) -> tuple[float, float]:
    """Порог, максимизирующий F1 класса 1 на валидации."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec + 1e-12), 0)[:-1]
    i = int(np.argmax(f1))
    return float(thr[i]), float(f1[i])


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    df = load_clean()
    y = (df[TARGET] == "Yes").astype(int)
    tr, va, te = split(df)
    pd.concat([
        pd.DataFrame({ID_COL: df.loc[idx, ID_COL], "split": name})
        for name, idx in (("train", tr), ("val", va), ("test", te))
    ]).to_csv(SPLIT_PATH, index=False)
    sizes = {"train": len(tr), "val": len(va), "test": len(te)}
    pos_rate = {k: round(float(y[i].mean()), 4) for k, i in (("train", tr), ("val", va),
                                                               ("test", te))}
    print(f"Размеры: {sizes}; доля ушедших: {pos_rate}")

    X = df[FEATURES]
    meta_models, preds = {}, {"val": {}, "test": {}}

    # baseline: «никто не уходит»
    dummy = DummyClassifier(strategy="most_frequent").fit(X.loc[tr], y[tr])
    models = {"dummy": (dummy, {"strategy": "most_frequent"})}

    for name, grid in GRIDS.items():
        scores = []
        for params in grid:
            m = FACTORIES[name](**params).fit(X.loc[tr], y[tr])
            ap = average_precision_score(y[va], m.predict_proba(X.loc[va])[:, 1])
            scores.append((ap, params, m))
            print(f"  {name} {params}: val PR-AUC={ap:.4f}")
        ap, params, m = max(scores, key=lambda t: t[0])
        models[name] = (m, params)

    for name, (m, params) in models.items():
        p_val = m.predict_proba(X.loc[va])[:, 1]
        p_test = m.predict_proba(X.loc[te])[:, 1]
        if name == "dummy":
            thr, f1v = 0.5, float(f1_score(y[va], (p_val >= 0.5).astype(int), zero_division=0))
        else:
            thr, f1v = best_threshold(y[va], p_val)
        preds["val"][name], preds["test"][name] = p_val, p_test
        joblib.dump(m, MODELS_DIR / f"{name}.joblib")
        meta_models[name] = {"params": params, "threshold": thr, "val_f1": f1v,
                             "val_pr_auc": float(average_precision_score(y[va], p_val))}
        print(f"{name}: лучшие параметры {params}, порог={thr:.4f}, val F1={f1v:.4f}")

    best = max((n for n in meta_models if n != "dummy"), key=lambda n: meta_models[n]["val_f1"])
    data_hash = file_sha256()
    meta = {
        "model_version": f"{MODEL_VERSION}+{data_hash[:8]}",
        "best_model": best,
        "selection": "лучшая по F1 на валидации; порог — максимум F1 на валидации",
        "data_sha256": data_hash,
        "seed": SEED,
        "sklearn_version": sklearn.__version__,
        "features": FEATURES,
        "cat_features": CAT_FEATURES,
        "num_features": NUM_FEATURES,
        "split_sizes": sizes,
        "positive_rate": pos_rate,
        "models": meta_models,
    }
    (MODELS_DIR / "metadata.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    for split_name, idx in (("val", va), ("test", te)):
        out = pd.DataFrame({ID_COL: df.loc[idx, ID_COL].values, "y": y[idx].values})
        for name, p in preds[split_name].items():
            out[f"p_{name}"] = p
        out.to_csv(REPORTS_DIR / f"predictions_{split_name}.csv", index=False)
    print(f"Лучшая модель (по валидации): {best}")


if __name__ == "__main__":
    main()
