"""Нагрузочный тест сервиса (httpx + asyncio, открытая модель нагрузки).

1. t_model — время predict_proba одного клиента внутри процесса (без HTTP).
2. Для каждого числа процессов uvicorn (1 и N):
   a) последовательные запросы -> среднее и p95 времени одного запроса;
   b) ступенчатый рост целевого RPS (нагрузку дают --clients процессов-генераторов,
      т.к. один asyncio-клиент на Windows сам упирается в ~150–200 RPS); ступень «устойчива», если
      достигнутый RPS ≥ 95 % целевого, ошибок < 1 % и p95 ≤ 100 мс (требование R7).
      Задержка считается от запланированного момента отправки (учёт очереди).
Выход: reports/loadtest.json.  Запуск: python -m loadtest.run_loadtest [--workers 1 4]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import httpx
import joblib
import numpy as np
import pandas as pd

from src.config import FEATURES, ID_COL, MODELS_DIR, REPORTS_DIR, SPLIT_PATH, load_clean

ROOT = Path(__file__).resolve().parents[1]
RATES = [25, 50, 75, 100, 150, 200, 250, 300, 350, 400, 500, 600, 800, 1000, 1200]
STEP_SECONDS = 6
P95_LIMIT_MS = 100.0


def payloads(n: int = 200) -> list[dict]:
    df = load_clean().merge(pd.read_csv(SPLIT_PATH), on=ID_COL)
    df = df[df.split == "test"].drop(columns=["split", "Churn"]).head(n)
    return json.loads(df.to_json(orient="records"))


def model_time_ms(rows: list[dict], reps: int = 300, omp: int | None = None) -> dict:
    from threadpoolctl import threadpool_limits

    meta = json.loads((MODELS_DIR / "metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(MODELS_DIR / f"{meta['best_model']}.joblib")
    ts = []
    with threadpool_limits(limits=omp):
        for i in range(reps):
            X = pd.DataFrame([rows[i % len(rows)]])[FEATURES]
            t0 = time.perf_counter()
            model.predict_proba(X)
            ts.append((time.perf_counter() - t0) * 1000)
    return {"mean_ms": float(np.mean(ts)), "p95_ms": float(np.percentile(ts, 95))}


def start_server(workers: int, port: int, omp: int | None) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "uvicorn", "service.app:app", "--port", str(port),
           "--workers", str(workers), "--log-level", "warning"]
    env = dict(os.environ)
    if omp:
        env["OMP_NUM_THREADS"] = str(omp)
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env)
    for _ in range(120):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                time.sleep(5 if workers > 1 else 1)  # дать подняться всем процессам
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    stop_server(proc)
    raise RuntimeError("сервер не поднялся")


def stop_server(proc: subprocess.Popen) -> None:
    if platform.system() == "Windows":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                       capture_output=True, check=False)
    else:
        proc.terminate()
    proc.wait(timeout=30)


async def sequential(url: str, rows: list[dict], n: int = 300) -> dict:
    lat = []
    async with httpx.AsyncClient(timeout=10) as c:
        for i in range(20):  # прогрев
            await c.post(url, json=rows[i % len(rows)])
        for i in range(n):
            t0 = time.perf_counter()
            r = await c.post(url, json=rows[i % len(rows)])
            r.raise_for_status()
            lat.append((time.perf_counter() - t0) * 1000)
    return {"n": n, "mean_ms": float(np.mean(lat)), "p95_ms": float(np.percentile(lat, 95))}


async def _open_loop(url: str, rows: list[dict] | None, rate: float, n: int,
                     t_start: float) -> tuple[list[float], int, float]:
    """Отправляет n запросов с частотой rate, начиная с момента t_start (time.time)."""
    lat: list[float] = []
    errors = 0
    limits = httpx.Limits(max_connections=1000, max_keepalive_connections=1000)
    async with httpx.AsyncClient(timeout=10, limits=limits) as c:
        # прогрев: открыть соединения до старта замера
        await asyncio.gather(*(c.get(url.rsplit("/", 1)[0] + "/health") for _ in range(8)),
                             return_exceptions=True)
        await asyncio.sleep(max(0.0, t_start - time.time()))
        start = time.perf_counter()

        async def one(i: int) -> None:
            nonlocal errors
            planned = start + i / rate
            delay = planned - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            try:
                if rows is None:
                    r = await c.get(url)
                else:
                    r = await c.post(url, json=rows[i % len(rows)])
                if r.status_code != 200:
                    errors += 1
                    return
            except httpx.HTTPError:
                errors += 1
                return
            lat.append((time.perf_counter() - planned) * 1000)

        await asyncio.gather(*(one(i) for i in range(n)))
        elapsed = time.perf_counter() - start
    return lat, errors, elapsed


def _client_proc(args: tuple) -> tuple[list[float], int, float]:
    return asyncio.run(_open_loop(*args))


def run_step(pool, url: str, rows: list[dict] | None, rate: int, clients: int) -> dict:
    """Нагрузка rate RPS делится поровну между clients процессами-генераторами."""
    n_each = rate * STEP_SECONDS // clients
    t_start = time.time() + 2.0  # синхронный старт всех генераторов (после прогрева)
    parts = pool.map(_client_proc, [(url, rows, rate / clients, n_each, t_start)] * clients)
    lat = [x for p in parts for x in p[0]]
    errors = sum(p[1] for p in parts)
    elapsed = max(p[2] for p in parts)
    n = n_each * clients
    achieved = len(lat) / elapsed
    p95 = float(np.percentile(lat, 95)) if lat else math.inf
    err_rate = errors / n
    ok = achieved >= 0.95 * rate and err_rate < 0.01 and p95 <= P95_LIMIT_MS
    return {"target_rps": rate, "achieved_rps": round(achieved, 1),
            "mean_ms": round(float(np.mean(lat)), 2) if lat else None,
            "p95_ms": round(p95, 2), "error_rate": round(err_rate, 4), "sustainable": ok}


def capacity(pool, url: str, rows: list[dict] | None, clients: int) -> dict:
    """Два критерия: sla — RPS выдержан, ошибок < 1 %, p95 ≤ 100 мс;
    throughput — только RPS выдержан и ошибок < 1 % (без ограничения задержки)."""
    steps, best_sla, best_thr = [], 0, 0
    for rate in RATES:
        s = run_step(pool, url, rows, rate, clients)
        thr_ok = s["achieved_rps"] >= 0.95 * rate and s["error_rate"] < 0.01
        s["throughput_ok"] = thr_ok
        steps.append(s)
        print(f"    {s}")
        if s["sustainable"] and best_sla == best_thr:
            best_sla = rate
        if not thr_ok:
            break
        best_thr = rate
        time.sleep(1)
    return {"max_sustainable_rps": best_sla, "max_throughput_rps": best_thr, "steps": steps}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--omp", type=int, default=1,
                    help="OMP_NUM_THREADS для процессов сервиса (0 = не задавать)")
    ap.add_argument("--client-check", action="store_true",
                    help="измерить потолок самого клиента на GET /health")
    ap.add_argument("--clients", type=int, default=4, help="процессов-генераторов нагрузки")
    ap.add_argument("--repeat", type=int, default=2, help="повторов на конфигурацию")
    ap.add_argument("--out", default="loadtest.json")
    args = ap.parse_args()
    omp = args.omp or None

    rows = payloads()
    out = {
        "machine": {"os": platform.platform(), "cpu_count": os.cpu_count(),
                    "python": platform.python_version()},
        "criteria": {"step_seconds": STEP_SECONDS, "p95_limit_ms": P95_LIMIT_MS,
                     "min_achieved_share": 0.95, "max_error_rate": 0.01},
        "omp_num_threads": omp,
        "client_processes": args.clients,
        "model_inference": model_time_ms(rows, omp=omp),
        "runs": {},
    }
    print(f"t_model: {out['model_inference']}")
    for w in args.workers:
        port = 8100 + w
        url = f"http://127.0.0.1:{port}/predict"
        reps = []
        for rep in range(args.repeat):
            print(f"== workers={w}, повтор {rep + 1}")
            proc = start_server(w, port, omp)
            try:
                seq = asyncio.run(sequential(url, rows))
                print(f"  последовательно: {seq}")
                with mp.Pool(args.clients) as pool:
                    cap = capacity(pool, url, rows, args.clients)
                run = {"sequential": seq, **cap}
                if args.client_check and rep == 0:
                    print("  потолок клиента (GET /health):")
                    with mp.Pool(args.clients) as pool:
                        hc = capacity(pool, url.replace("/predict", "/health"), None,
                                      args.clients)
                    run["client_ceiling_health_rps"] = hc["max_throughput_rps"]
            finally:
                stop_server(proc)
            reps.append(run)
            print(f"  SLA-ёмкость: {cap['max_sustainable_rps']}, "
                  f"пропускная способность: {cap['max_throughput_rps']}")
        out["runs"][str(w)] = {
            "repeats": reps,
            "sla_rps_range": [min(r["max_sustainable_rps"] for r in reps),
                              max(r["max_sustainable_rps"] for r in reps)],
            "throughput_rps_range": [min(r["max_throughput_rps"] for r in reps),
                                     max(r["max_throughput_rps"] for r in reps)],
            "sequential_mean_ms": float(np.mean([r["sequential"]["mean_ms"] for r in reps])),
            "sequential_p95_ms": float(np.mean([r["sequential"]["p95_ms"] for r in reps])),
        }
    (REPORTS_DIR / args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                               encoding="utf-8")


if __name__ == "__main__":
    main()
