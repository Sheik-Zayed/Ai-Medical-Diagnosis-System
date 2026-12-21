"""
Smoke-test for the standalone Parkinson's model (parkinsons_model.pkl).

Bug #8 Fix: Updated to unpack the dict format saved by the fixed test.py,
instead of the old tuple format.

Old format:  model, scaler = pickle.load(f)          ← tuple (BROKEN)
New format:  data = pickle.load(f); model = data["model"]  ← dict (CORRECT)
"""

import pickle
import pandas as pd

# --- Load saved model (dict format) ---
with open("models/parkinsons_model.pkl", "rb") as f:
    model_data = pickle.load(f)

model    = model_data["model"]
scaler   = model_data["scaler"]
features = model_data["features"]

print(f"Model: {model_data['model_name']}")
print(f"Accuracy: {model_data['accuracy'] * 100:.1f}%")
print(f"F1-Score: {model_data['f1_score'] * 100:.1f}%")

# --- Load dataset for a sample input ---
df = pd.read_csv("data/parkinsons.csv")
df = df.drop(columns=["name"])
X = df[features]   # Use only the features the model was trained on

# Take one sample row
sample = X.iloc[[0]]

# Apply scaling
sample_scaled = scaler.transform(sample)

# Predict
prediction = model.predict(sample_scaled)

result_label = "Parkinson's Detected" if prediction[0] == 1 else "Healthy"
print(f"\nSample row prediction: {result_label}")
print("Raw prediction value:", prediction)
