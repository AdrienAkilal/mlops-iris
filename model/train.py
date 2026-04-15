"""
Script d'entraînement - Dataset Iris
Entraîne un RandomForest, évalue les métriques, sauvegarde le modèle.
"""

import os
import pickle
import json
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, f1_score, classification_report

# ── Paramètres ──────────────────────────────────────────────
MODEL_PATH = os.getenv("MODEL_PATH", "model/model.pkl")
METRICS_PATH = os.getenv("METRICS_PATH", "model/metrics.json")
RANDOM_STATE = 42
TEST_SIZE = 0.2


def train():
    print("=== Chargement du dataset Iris ===")
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    target_names = iris.target_names

    print(f"  Samples : {len(X)}")
    print(f"  Features : {feature_names}")
    print(f"  Classes  : {list(target_names)}")

    # ── Split ──────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\nTrain : {len(X_train)} | Test : {len(X_test)}")

    # ── Pipeline : scaling + RandomForest ──────────────────
    print("\n=== Entraînement du modèle ===")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=RANDOM_STATE
        ))
    ])
    pipeline.fit(X_train, y_train)

    # ── Évaluation ────────────────────────────────────────
    print("\n=== Évaluation ===")
    y_pred = pipeline.predict(X_test)

    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted")
    f1        = f1_score(y_test, y_pred, average="weighted")

    print(f"  Accuracy  : {accuracy:.4f}")
    print(f"  Precision : {precision:.4f}")
    print(f"  F1-score  : {f1:.4f}")
    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred, target_names=target_names))

    # ── Sauvegarde du modèle ───────────────────────────────
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": pipeline, "feature_names": feature_names, "target_names": list(target_names)}, f)
    print(f"\nModèle sauvegardé → {MODEL_PATH}")

    # ── Sauvegarde des métriques ───────────────────────────
    metrics = {"accuracy": round(accuracy, 4), "precision": round(precision, 4), "f1_score": round(f1, 4)}
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Métriques sauvegardées → {METRICS_PATH}")

    return metrics


if __name__ == "__main__":
    metrics = train()
    print("\n✅ Entraînement terminé :", metrics)
