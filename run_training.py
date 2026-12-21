import os
import pickle
import numpy as np
import pandas as pd

from src.preprocess import load_data, preprocess_and_split
from src.train import train_models
from src.evaluate import evaluate_models

# ------------------------------------------------------------------
# Dataset configuration: (csv_path, target_column)
# ------------------------------------------------------------------
datasets = {
    "diabetes":   ("data/diabetes.csv",           "Outcome"),
    "heart":      ("data/heart_disease_uci.csv",  "num"),
    "parkinsons": ("data/parkinsons.csv",          "status"),
}

# Bug #3 Fix: Columns in the Pima Indians Diabetes dataset where a value of 0
# is physiologically impossible and actually represents a missing measurement.
# Replace them with NaN so that fillna(mean) in preprocess_data() can fix them.
DIABETES_ZERO_INVALID_COLS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]

# ------------------------------------------------------------------
# Training loop
# ------------------------------------------------------------------
final_models = {}

for name, (path, target) in datasets.items():
    df = load_data(path)

    # --- Disease-specific preprocessing ---

    if name == "heart":
        # Binarise multi-class target: 0 = no disease, 1 = disease (any severity)
        df[target] = df[target].apply(lambda x: 1 if x > 0 else 0)

    if name == "diabetes":
        # Bug #3 Fix: Treat impossible zeros as missing values
        df[DIABETES_ZERO_INVALID_COLS] = df[DIABETES_ZERO_INVALID_COLS].replace(0, np.nan)

    _, _, X_train, X_test, y_train, y_test, scaler, feature_names = preprocess_and_split(df, target)

    models = train_models(X_train, y_train)
    results = evaluate_models(models, X_test, y_test)

    # Bug #4 partial fix: Use weighted F1-score for model selection
    # (more robust than raw accuracy when classes are imbalanced)
    best_model_name = max(results, key=lambda x: results[x]["f1_score"])
    best_model = models[best_model_name]

    final_models[name] = {
        "model":      best_model,
        "scaler":     scaler,
        "model_name": best_model_name,
        "accuracy":   results[best_model_name]["accuracy"],
        "f1_score":   results[best_model_name]["f1_score"],
        "features":   feature_names,
    }

    # Bug #5 Fix: Replaced bare debug print with informative structured output
    print(
        f"[{name:10s}] Best: {best_model_name:<22s} | "
        f"Accuracy: {results[best_model_name]['accuracy']:.3f} | "
        f"F1: {results[best_model_name]['f1_score']:.3f}"
    )

# ------------------------------------------------------------------
# Save all models to a single file
# ------------------------------------------------------------------
os.makedirs("models", exist_ok=True)
with open("models/trained_models.pkl", "wb") as f:
    pickle.dump(final_models, f)

print("\nAll models trained and saved to models/trained_models.pkl")