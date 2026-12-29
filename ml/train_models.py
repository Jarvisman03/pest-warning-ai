"""
ml/train_models.py
Trains and compares Random Forest and XGBoost classifiers for Cabbage & Tomato
pest outbreak risk prediction using 5-fold Stratified Cross-Validation.
Saves the trained pipelines to models/pest_models.joblib and metrics to models/metrics.json.
"""
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


def generate_cabbage_tomato_dataset(n_samples: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generates a realistic agronomic dataset for Cabbage & Tomato across MP districts."""
    rng = np.random.default_rng(seed)
    crops = ["Cabbage", "Tomato"]
    cabbage_stages = ["Seedling", "Vegetative", "Head Formation", "Maturity"]
    tomato_stages = ["Seedling", "Vegetative", "Flowering", "Fruit Set"]
    regions = ["Bhopal", "Sagar", "Jabalpur", "Indore", "Betul", "Sehore"]

    rows = []
    for _ in range(n_samples):
        crop = rng.choice(crops)
        stage = rng.choice(cabbage_stages if crop == "Cabbage" else tomato_stages)
        region = rng.choice(regions)

        if crop == "Cabbage":
            temp = float(np.clip(rng.normal(22.0, 5.5), 10.0, 36.0))
            rh = float(np.clip(rng.normal(72.0, 14.0), 30.0, 98.0))
            rain_7d = float(np.clip(rng.exponential(22.0), 0.0, 130.0))
        else:
            temp = float(np.clip(rng.normal(27.5, 5.0), 14.0, 42.0))
            rh = float(np.clip(rng.normal(68.0, 15.0), 25.0, 98.0))
            rain_7d = float(np.clip(rng.exponential(18.0), 0.0, 130.0))

        thi = 0.8 * temp + (rh / 100.0) * (temp - 14.4) + 46.4

        # Agronomic risk score aligned with Cabbage (DBM, Black Rot, Downy Mildew) & Tomato (Fruit Borer, ToLCV, Blight)
        score = 0.0
        if crop == "Cabbage":
            if 18.0 <= temp <= 30.0:
                score += 26
            if rh >= 75.0:
                score += 34
            elif rh >= 62.0:
                score += 18
            if rain_7d >= 30.0:
                score += 20
            if stage in ("Vegetative", "Head Formation"):
                score += 16
        else:
            if 24.0 <= temp <= 34.0:
                score += 26
            if rh >= 72.0:
                score += 32
            elif rh >= 60.0:
                score += 18
            if rain_7d >= 25.0:
                score += 18
            if stage in ("Flowering", "Fruit Set"):
                score += 18

        score += rng.normal(0.0, 4.5)
        if score >= 66:
            risk = 2  # High
        elif score >= 44:
            risk = 1  # Medium
        else:
            risk = 0  # Low

        rows.append({
            "crop_type": crop,
            "crop_stage": stage,
            "region": region,
            "temperature_c": round(temp, 1),
            "humidity_pct": round(rh, 1),
            "rainfall_7d_mm": round(rain_7d, 1),
            "thi_index": round(thi, 2),
            "risk_label": risk,
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DATA_DIR, "cabbage_tomato_pest_dataset.csv"), index=False)
    return df


def train_and_save() -> dict:
    df = generate_cabbage_tomato_dataset()
    num_cols = ["temperature_c", "humidity_pct", "rainfall_7d_mm", "thi_index"]
    cat_cols = ["crop_type", "crop_stage", "region"]

    X = df[num_cols + cat_cols]
    y = df["risk_label"]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

    rf_pipe = Pipeline([
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced", random_state=42)),
    ])

    xgb_pipe = Pipeline([
        ("prep", preprocessor),
        ("clf", XGBClassifier(n_estimators=250, learning_rate=0.05, max_depth=6, subsample=0.85, colsample_bytree=0.85, random_state=42, eval_metric="mlogloss")),
    ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]

    metrics = {}
    for name, pipe in [("Random Forest", rf_pipe), ("XGBoost", xgb_pipe)]:
        res = cross_validate(pipe, X, y, cv=cv, scoring=scoring)
        metrics[name] = {
            "accuracy": round(float(res["test_accuracy"].mean() * 100), 2),
            "precision_macro": round(float(res["test_precision_macro"].mean() * 100), 2),
            "recall_macro": round(float(res["test_recall_macro"].mean() * 100), 2),
            "f1_macro": round(float(res["test_f1_macro"].mean() * 100), 2),
        }
        pipe.fit(X, y)

    bundle = {
        "rf_model": rf_pipe,
        "xgb_model": xgb_pipe,
        "feature_cols": num_cols + cat_cols,
        "label_map": {0: "Low", 1: "Medium", 2: "High"},
    }
    joblib.dump(bundle, os.path.join(MODEL_DIR, "pest_models.joblib"))
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Training complete! Metrics:", json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    train_and_save()
