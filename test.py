"""
Standalone Parkinson's disease training + save script.

Bug #8 Fix: Now saves using the same dict format as run_training.py
so the output is compatible with app.py.

Previously saved: (model, scaler)        ← tuple format (WRONG)
Now saves:        {"model": ..., ...}    ← dict format (CORRECT)
"""

import os
import pickle
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

# --- Load & Prepare Data ---
df = pd.read_csv("data/parkinsons.csv")
df = df.drop(columns=["name"])

X = df.drop(columns=["status"])
y = df["status"]

print("Shape:", X.shape, y.shape)

# --- Split (stratified to preserve 75/25 class ratio) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- Scale (fit on training split only to prevent data leakage) ---
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- Train ---
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "SVM":                 SVC(probability=True, class_weight="balanced"),
    "Random Forest":       RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42),
}

trained_models = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    trained_models[name] = model

# --- Evaluate ---
accuracy_results = {}
f1_results = {}

for name, model in trained_models.items():
    preds = model.predict(X_test)
    accuracy_results[name] = accuracy_score(y_test, preds)
    f1_results[name] = f1_score(y_test, preds, average="weighted")

print("Accuracy:", accuracy_results)
print("F1 Score:", f1_results)

# Select best by F1-score
best_model_name = max(f1_results, key=f1_results.get)
best_model = trained_models[best_model_name]

print("Best Model:", best_model_name)

# --- Save (dict format — consistent with run_training.py and app.py) ---
model_payload = {
    "model":      best_model,
    "scaler":     scaler,
    "model_name": best_model_name,
    "accuracy":   accuracy_results[best_model_name],
    "f1_score":   f1_results[best_model_name],
    "features":   list(X.columns),
}

os.makedirs("models", exist_ok=True)
with open("models/parkinsons_model.pkl", "wb") as f:
    pickle.dump(model_payload, f)

print("Saved to models/parkinsons_model.pkl")