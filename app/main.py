"""
API de prédiction - Iris Classifier
Endpoints : GET /health | POST /predict
"""

import os
import pickle
import logging
from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── App ───────────────────────────────────────────────────────
app = FastAPI(
    title="Iris Classifier API",
    description="API MLOps – prédit l'espèce d'une fleur Iris à partir de 4 mesures.",
    version="1.0.0",
)

# ── Chargement du modèle ──────────────────────────────────────
MODEL_PATH = os.getenv("MODEL_PATH", "model/model.pkl")
_artifact = None


def load_model():
    global _artifact
    if _artifact is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}. Lance d'abord model/train.py")
        with open(MODEL_PATH, "rb") as f:
            _artifact = pickle.load(f)
        logger.info("Modèle chargé depuis %s", MODEL_PATH)
    return _artifact


@app.on_event("startup")
def startup_event():
    try:
        load_model()
        logger.info("API prête.")
    except FileNotFoundError as e:
        logger.warning(str(e))


# ── Schémas Pydantic ──────────────────────────────────────────
class PredictRequest(BaseModel):
    features: List[float] = Field(
        ...,
        min_items=4,
        max_items=4,
        example=[5.1, 3.5, 1.4, 0.2],
        description="[sepal_length, sepal_width, petal_length, petal_width] en cm",
    )


class PredictResponse(BaseModel):
    prediction: int
    label: str
    probabilities: dict


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_path: str


# ── Endpoints ─────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["Monitoring"])
def health():
    """Vérifie que l'API et le modèle sont opérationnels."""
    model_loaded = os.path.exists(MODEL_PATH)
    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        model_loaded=model_loaded,
        model_path=MODEL_PATH,
    )


@app.post("/predict", response_model=PredictResponse, tags=["Prédiction"])
def predict(request: PredictRequest):
    """
    Prédit l'espèce d'une fleur Iris.

    - **features** : liste de 4 valeurs [sepal_length, sepal_width, petal_length, petal_width]
    """
    try:
        artifact = load_model()
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))

    model        = artifact["model"]
    target_names = artifact["target_names"]

    X = [request.features]
    pred_idx  = int(model.predict(X)[0])
    pred_proba = model.predict_proba(X)[0]

    probabilities = {target_names[i]: round(float(p), 4) for i, p in enumerate(pred_proba)}

    logger.info("Prédiction : %s (idx=%d) | features=%s", target_names[pred_idx], pred_idx, request.features)

    return PredictResponse(
        prediction=pred_idx,
        label=target_names[pred_idx],
        probabilities=probabilities,
    )
