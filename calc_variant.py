"""Ручные расчёты варианта 4 с промежуточными значениями и сверкой с контрольными.

Запуск: python calc_variant.py   (код возврата 1, если что-то не сошлось)
"""
from __future__ import annotations

import math
import sys

FAILS: list[str] = []


def check(name: str, value: float, expected: float, tol: float = 1e-9) -> None:
    ok = abs(value - expected) <= tol
    print(f"  [{'OK' if ok else 'FAIL'}] {name}: {value} (контроль {expected})")
    if not ok:
        FAILS.append(name)


def task1() -> None:
    print("Задание 1. Минимальный объём теста")
    z, p, d = 1.96, 0.80, 0.020
    z2 = z**2
    pq = p * (1 - p)
    d2 = d**2
    n_raw = z2 * pq / d2
    n = math.ceil(n_raw)
    print(f"  n = z²·p(1−p)/d² = {z2:.4f}·{pq:.2f}/{d2:.4f} = {z2 * pq:.6f}/{d2:.4f} "
          f"= {n_raw:.2f} -> ⌈⌉ = {n}")
    check("n", n, 1537)

    n_total = 7043
    n_test = math.ceil(0.20 * n_total)  # так train_test_split округляет test_size=0.2
    d_real = z * math.sqrt(pq / n_test)
    print(f"  Реальный тест: ⌈0,2·{n_total}⌉ = {n_test} {'<' if n_test < n else '>='} {n}")
    print(f"  Достижимая полуширина ДИ при n={n_test}: d = z·√(p(1−p)/n) = "
          f"1,96·√({pq:.2f}/{n_test}) = {d_real:.4f}")


def task2() -> None:
    print("Задание 2. Разбиение и baseline (N = 7000, π = 0,27)")
    N, pi = 7000, 0.27
    tr, va, te = round(0.6 * N), round(0.2 * N), round(0.2 * N)
    print(f"  train = 0,6·{N} = {tr}; val = 0,2·{N} = {va}; test = 0,2·{N} = {te}")
    check("train", tr, 4200)
    check("val", va, 1400)
    check("test", te, 1400)
    acc = max(pi, 1 - pi)
    print(f"  accuracy большинства = max({pi}; {1 - pi:.2f}) = {acc:.2f}")
    check("baseline", round(acc, 2), 0.73)
    pos = te * pi
    print(f"  положительных в тесте = {te}·{pi} = {pos:.0f}")
    check("positives_test", round(pos), 378)


def task3() -> None:
    print("Задание 3.1. Ёмкость (RPS = 300, t = 10 мс, u = 0,75)")
    rps, t_ms, u = 300, 10, 0.75
    mu = 1000 / t_ms
    mu_eff = mu * u
    n_raw = rps / mu_eff
    n = math.ceil(n_raw)
    print(f"  μ = 1000/t = 1000/{t_ms} = {mu:.0f} зап/с на процесс")
    print(f"  μ·u = {mu:.0f}·{u} = {mu_eff:.0f} зап/с")
    print(f"  N = ⌈RPS/(μ·u)⌉ = ⌈{rps}/{mu_eff:.0f}⌉ = ⌈{n_raw:.2f}⌉ = {n}; N+1 = {n + 1}")
    check("mu", mu, 100)
    check("mu_eff", mu_eff, 75)
    check("N", n, 4)
    check("N+1", n + 1, 5)

    print("Задание 3.2. PSI (ожидаемые доли 0,25)")
    e = 0.25
    qs = [0.18, 0.22, 0.27, 0.33]
    total = 0.0
    for i, q in enumerate(qs, 1):
        term = (q - e) * math.log(q / e)
        total += term
        print(f"  i={i}: ({q} − {e})·ln({q}/{e}) = {q - e:+.2f}·{math.log(q / e):+.5f} "
              f"= {term:.5f}")
    status = "стабильно" if total < 0.1 else ("предупреждение" if total <= 0.25 else "тревога")
    print(f"  PSI = {total:.5f} -> {status}")
    check("PSI", round(total, 3), 0.051, tol=1e-9)


def task4() -> None:
    print("Задание 4. Disparate impact (правило четырёх пятых)")
    n_a, ok_a, n_b, ok_b, ok_b2 = 1200, 540, 500, 150, 210
    sel_a, sel_b = ok_a / n_a, ok_b / n_b
    di = sel_b / sel_a
    print(f"  sel_A = {ok_a}/{n_a} = {sel_a:.2f}; sel_B = {ok_b}/{n_b} = {sel_b:.2f}")
    print(f"  DI = sel_B/sel_A = {sel_b:.2f}/{sel_a:.2f} = {di:.4f} -> "
          f"{'проходит' if di >= 0.8 else 'нарушение'} (порог 0,8)")
    check("sel_A", round(sel_a, 2), 0.45)
    check("sel_B", round(sel_b, 2), 0.30)
    check("DI", round(di, 3), 0.667)
    sel_b2 = ok_b2 / n_b
    di2 = sel_b2 / sel_a
    print(f"  После смены порога: sel_B′ = {ok_b2}/{n_b} = {sel_b2:.2f}; "
          f"DI′ = {sel_b2:.2f}/{sel_a:.2f} = {di2:.4f} -> "
          f"{'проходит' if di2 >= 0.8 else 'нарушение'}")
    print(f"  Дополнительно отобрано в B: {ok_b2 - ok_b} клиентов "
          f"(+{(sel_b2 - sel_b) * 100:.0f} п.п.)")
    check("sel_B'", round(sel_b2, 2), 0.42)
    check("DI'", round(di2, 3), 0.933)


if __name__ == "__main__":
    task1()
    task2()
    task3()
    task4()
    print("ИТОГ:", "всё сошлось" if not FAILS else f"не сошлось: {FAILS}")
    sys.exit(1 if FAILS else 0)
