from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
FEATURES = [
    "age",
    "family_history",
    "breast_lump",
    "nipple_discharge",
    "breast_pain",
    "skin_dimpling",
    "redness",
    "swelling",
    "shape_change",
]
TARGET = "risk_level"
LABELS = {
    0: "Low Risk",
    1: "Moderate Risk",
    2: "High Risk",
}


@dataclass
class TrainingArtifacts:
    accuracy: float
    report: str
    rows: int


def _score_row(row: dict[str, int]) -> int:
    score = 0
    score += 2 if row["age"] >= 50 else 1 if row["age"] >= 40 else 0
    score += 2 * row["family_history"]
    score += 3 * row["breast_lump"]
    score += 2 * row["nipple_discharge"]
    score += row["breast_pain"]
    score += 2 * row["skin_dimpling"]
    score += row["redness"]
    score += row["swelling"]
    score += 2 * row["shape_change"]
    return score


def generate_dataset(samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, int]] = []

    for _ in range(samples):
        row = {
            "age": int(rng.integers(20, 76)),
            "family_history": int(rng.choice([0, 1], p=[0.7, 0.3])),
            "breast_lump": int(rng.choice([0, 1], p=[0.76, 0.24])),
            "nipple_discharge": int(rng.choice([0, 1], p=[0.86, 0.14])),
            "breast_pain": int(rng.choice([0, 1], p=[0.62, 0.38])),
            "skin_dimpling": int(rng.choice([0, 1], p=[0.9, 0.1])),
            "redness": int(rng.choice([0, 1], p=[0.84, 0.16])),
            "swelling": int(rng.choice([0, 1], p=[0.85, 0.15])),
            "shape_change": int(rng.choice([0, 1], p=[0.88, 0.12])),
        }

        score = _score_row(row)
        noise = int(rng.integers(-1, 2))
        adjusted = score + noise

        if adjusted <= 2:
            row[TARGET] = 0
        elif adjusted <= 6:
            row[TARGET] = 1
        else:
            row[TARGET] = 2

        rows.append(row)

    return pd.DataFrame(rows)


def train_and_save_model(samples: int = 1200, seed: int = 42) -> TrainingArtifacts:
    data = generate_dataset(samples=samples, seed=seed)
    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=250,
        max_depth=8,
        min_samples_split=4,
        random_state=seed,
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(
        y_test,
        predictions,
        target_names=[LABELS[0], LABELS[1], LABELS[2]],
        zero_division=0,
    )

    joblib.dump({"model": model, "features": FEATURES, "labels": LABELS}, MODEL_PATH)
    return TrainingArtifacts(accuracy=accuracy, report=report, rows=len(data))


def load_model():
    if not MODEL_PATH.exists():
        train_and_save_model()
    return joblib.load(MODEL_PATH)


def build_suggestion(predicted_class: int) -> str:
    if predicted_class == 2:
        return (
            "High-risk symptom pattern detected. Please arrange an in-person clinical "
            "breast examination and imaging review as soon as possible."
        )
    if predicted_class == 1:
        return (
            "Moderate-risk symptom pattern detected. Book a doctor consultation soon, "
            "especially if symptoms are new or getting worse."
        )
    return (
        "Low-risk symptom pattern detected. Keep monitoring symptoms and seek medical "
        "advice if you notice a lump, discharge, dimpling, or shape change."
    )
