# 🌸 Iris Classifier – Mini projet MLOps

Service de prédiction d'espèces de fleurs Iris, packagé en API FastAPI et conteneurisé avec Docker, avec pipeline CI GitHub Actions.

---

## Stack technique

| Composant | Outil |
|-----------|-------|
| Dataset | Iris (sklearn) |
| Modèle | RandomForest (scikit-learn) |
| API | FastAPI + Uvicorn |
| Container | Docker (multi-stage) |
| CI | GitHub Actions |
| Registre | GitHub Container Registry (ghcr.io) |

---

## Structure du projet

```
mlops-project/
├── model/
│   └── train.py          # Script d'entraînement
├── app/
│   └── main.py           # API FastAPI
├── .github/
│   └── workflows/
│       ├── feature.yml   # CI : branche feature/* → train
│       └── develop.yml   # CI : branche develop  → train + build + push
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Lancer le projet en local

### 1. Entraîner le modèle

```bash
pip install -r requirements.txt
python model/train.py
# → model/model.pkl + model/metrics.json
```

### 2. Démarrer l'API

```bash
uvicorn app.main:app --reload
# → http://localhost:8000/docs
```

### 3. Tester les endpoints

```bash
# Health check
curl http://localhost:8000/health

# Prédiction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

Réponse attendue :
```json
{
  "prediction": 0,
  "label": "setosa",
  "probabilities": { "setosa": 0.97, "versicolor": 0.02, "virginica": 0.01 }
}
```

---

## Docker

```bash
# Build
docker build -t iris-classifier .

# Run
docker run -p 8000:8000 iris-classifier

# Test
curl http://localhost:8000/health
```

---

## Pipelines CI/CD

| Branche | Actions déclenchées |
|---------|---------------------|
| `feature/*` | install deps → train model |
| `develop` | install deps → train model → build image → push ghcr.io |

### Secrets requis (GitHub)

Aucun secret supplémentaire nécessaire : le push vers ghcr.io utilise le `GITHUB_TOKEN` automatique.

---

## Métriques du modèle (exemple)

```json
{
  "accuracy": 0.9667,
  "precision": 0.9667,
  "f1_score": 0.9667
}
```
