# ── Stage 1 : build & train ──────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY model/ model/
RUN python model/train.py

# ── Stage 2 : image finale légère ────────────────────────────
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Récupère le modèle entraîné depuis le builder
COPY --from=builder /app/model/model.pkl  model/model.pkl
COPY --from=builder /app/model/metrics.json model/metrics.json

COPY app/ app/

ENV MODEL_PATH=model/model.pkl
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
