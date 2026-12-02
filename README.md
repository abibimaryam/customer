# Отток клиентов телеком (вариант 4)

Учебный ML-проект. Модель прогнозирует, уйдёт ли клиент (IBM Telco Customer Churn), чтобы отдел удержания решал, кому предложить скидку. Есть REST-сервис, Docker, CI с воротами качества, мониторинг дрейфа (PSI) и аудит справедливости.

Полный отчёт: [`report.md`](report.md) (или `report.docx`, его собирает `.\run.ps1 report`).

## Быстрый старт (Windows PowerShell)

```powershell
conda create -n churn python=3.11 -y
conda activate churn
.\run.ps1 install
.\run.ps1 all
```

`all` выполняет: загрузку и проверку данных → проверки данных → ручные расчёты → обучение → оценку → ворота качества → PSI → справедливость → ruff → pytest.

## Цели `run.ps1`

| Цель | Что делает |
|---|---|
| `data` | Скачивает CSV в `data/raw/`: Kaggle, иначе OpenML 42178. Если файл уже есть, проверяет форму и хэш |
| `checks` | `src/data_checks.py` → `reports/data_checks.json` |
| `calc` | `calc_variant.py`: ручные расчёты и сверка с контрольными значениями |
| `train` / `evaluate` | Обучение (порог по валидации) и метрики на тесте с бутстрепом → `reports/metrics.json`, `calibration.png` |
| `gate` | Ворота качества: F1 ≥ 0,58, recall ≥ 0,70, ECE ≤ 0,05 |
| `psi` | `monitoring/psi.py` → `reports/psi.json` |
| `fairness` | `src/fairness.py` → `reports/fairness.json`, `fairness_tradeoff.png` |
| `lint` / `test` | ruff / pytest |
| `serve` | uvicorn на :8000, 5 процессов |
| `loadtest` | Нагрузочный тест → `reports/loadtest.json` (около 15 мин) |
| `docker` | Сборка и запуск образа (нужен Docker Desktop) |
| `report` | `report.md` → `report.docx` |

На Linux и в CI те же шаги запускаются как `python -m src.<модуль>` (см. `.github/workflows/ci.yml`).

## Веб-интерфейс

```powershell
conda activate churn
.\run.ps1 serve
```

Потом в браузере: http://127.0.0.1:8000/ — анкета клиента, вероятность ухода и рекомендация, предлагать ли скидку. Остановка сервиса: Ctrl+C.

## API

```powershell
curl.exe -s http://127.0.0.1:8000/health
curl.exe -s -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" --data-binary "@loadtest/sample_customer.json"
```

Swagger: http://127.0.0.1:8000/docs. Некорректный ввод возвращает 422.

## Структура

```
data/raw/            CSV (не коммитится)
src/                 config, download_data, data_checks, train, evaluate, quality_gate, fairness, build_report
service/             app.py (FastAPI), schemas.py (Pydantic)
monitoring/psi.py    PSI признаков и скоров
loadtest/            нагрузочный тест, пример запроса
tests/               pytest: схема, API, PSI, ворота качества
docs/                хартия, план мониторинга, модельная карточка, реестр рисков, материалы к защите
reports/             метрики (JSON), графики
calc_variant.py      ручные расчёты варианта 4
Dockerfile, .github/workflows/ci.yml, run.ps1
```

## Данные и версии

- `WA_Fn-UseC_-Telco-Customer-Churn.csv`, 7043 × 21, SHA-256 `88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a`.
- Модель `1.0.0+88be4b93`, seed 42.
- Версии библиотек — в `requirements.txt`.
