"""Ворота качества: F1, recall и ECE лучшей модели на тесте против порогов из требований.

Код возврата 1 при нарушении — CI падает. Запуск: python -m src.quality_gate
"""
from __future__ import annotations

import json
import sys

from src.config import QUALITY_GATES, REPORTS_DIR


def violations() -> list[str]:
    m = json.loads((REPORTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    r = m["models"][m["best_model"]]
    g = QUALITY_GATES
    out = []
    if r["f1"] < g["f1_min"]:
        out.append(f"F1 {r['f1']:.4f} < {g['f1_min']}")
    if r["recall"] < g["recall_min"]:
        out.append(f"recall {r['recall']:.4f} < {g['recall_min']}")
    if r["ece"] > g["ece_max"]:
        out.append(f"ECE {r['ece']:.4f} > {g['ece_max']}")
    key = f"{m['best_model']}_minus_dummy"
    if not m["paired_bootstrap_f1"][key]["significant"]:
        out.append("разница F1 с baseline статистически не значима")
    print(f"Модель {m['best_model']}: F1={r['f1']:.4f}, recall={r['recall']:.4f}, "
          f"ECE={r['ece']:.4f}; пороги {g}")
    return out


def main() -> int:
    v = violations()
    print("Ворота качества:", "ПРОЙДЕНЫ" if not v else f"НАРУШЕНЫ: {v}")
    return 1 if v else 0


if __name__ == "__main__":
    sys.exit(main())
