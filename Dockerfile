# Сервис прогноза оттока. Перед сборкой нужны артефакты в models/ (.\run.ps1 train).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    WORKERS=5

WORKDIR /app
COPY requirements-service.txt .
RUN pip install -r requirements-service.txt \
    && useradd --create-home --uid 10001 app

COPY --chown=app:app src/ src/
COPY --chown=app:app service/ service/
COPY --chown=app:app models/ models/

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
# WORKERS = N+1 = 5 по расчёту ёмкости (задание 3.1)
CMD ["sh", "-c", "uvicorn service.app:app --host 0.0.0.0 --port 8000 --workers ${WORKERS}"]
