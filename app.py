import streamlit as st
import pickle
import pandas as pd

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="AI Medical Diagnosis System", layout="wide")

st.title("🧠 AI Medical Diagnosis System")

# ------------------ LOAD MODELS ------------------
@st.cache_resource
def load_models():
    with open("models/trained_models.pkl", "rb") as f:
        return pickle.load(f)

models = load_models()

# ------------------ SIDEBAR ------------------
st.sidebar.header("Select Disease")

disease = st.sidebar.selectbox(
    "Choose Disease",
    ["diabetes", "heart", "parkinsons"]
)

# ------------------ MODEL DATA ------------------
model_data = models[disease]

model      = model_data["model"]
scaler     = model_data["scaler"]
features   = model_data["features"]
accuracy   = model_data["accuracy"]
model_name = model_data["model_name"]
# f1_score is present after the bug-fixed retrain; fall back gracefully for old .pkl files
f1         = model_data.get("f1_score", None)

# ------------------ SIDEBAR INFO ------------------
st.sidebar.markdown("### Model Details")
st.sidebar.write(f"**Model:** {model_name}")
# Bug #7 Fix: Show accuracy as a percentage, not a raw float
st.sidebar.write(f"**Accuracy:** {accuracy * 100:.1f}%")
if f1 is not None:
    st.sidebar.write(f"**F1-Score:** {f1 * 100:.1f}%")

# ------------------ CLINICAL BOUNDS (Bug #10 Fix) ------------------
# Reasonable min/max bounds for each known feature.
# Features not listed here will be left unbounded but still validated as numeric.
FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    # --- Diabetes ---
    "Pregnancies":              (0.0,   20.0),
    "Glucose":                  (0.0,  300.0),
    "BloodPressure":            (0.0,  200.0),
    "SkinThickness":            (0.0,  100.0),
    "Insulin":                  (0.0,  900.0),
    "BMI":                      (0.0,   70.0),
    "DiabetesPedigreeFunction": (0.0,    2.5),
    "Age":                      (1.0,  120.0),
    # --- Heart Disease ---
    "age":      (1.0,  120.0),
    "trestbps": (0.0,  250.0),
    "chol":     (0.0,  600.0),
    "thalch":   (0.0,  250.0),
    "oldpeak":  (-5.0,  10.0),
    "ca":       (0.0,    4.0),
    # --- Parkinson's (voice measurements) ---
    "MDVP:Fo(Hz)":      (0.0, 300.0),
    "MDVP:Fhi(Hz)":     (0.0, 600.0),
    "MDVP:Flo(Hz)":     (0.0, 300.0),
    "MDVP:Jitter(%)":   (0.0,   1.0),
    "MDVP:Jitter(Abs)": (0.0,   0.1),
    "MDVP:RAP":         (0.0,   1.0),
    "MDVP:PPQ":         (0.0,   1.0),
    "Jitter:DDP":       (0.0,   1.0),
    "MDVP:Shimmer":     (0.0,   1.0),
    "MDVP:Shimmer(dB)": (0.0,  10.0),
    "Shimmer:APQ3":     (0.0,   1.0),
    "Shimmer:APQ5":     (0.0,   1.0),
    "MDVP:APQ":         (0.0,   1.0),
    "Shimmer:DDA":      (0.0,   1.0),
    "NHR":              (0.0,   1.0),
    "HNR":              (0.0,  40.0),
    "RPDE":             (0.0,   1.0),
    "DFA":              (0.0,   1.0),
    "spread1":         (-10.0,  0.0),
    "spread2":          (0.0,   1.0),
    "D2":               (0.0,   5.0),
    "PPE":              (0.0,   1.0),
}

# ------------------ INPUT UI ------------------
st.subheader(f"{disease.capitalize()} Prediction")

st.info(
    "📝 Enter patient health metrics below. "
    "All fields start at their default minimum values — please fill in the actual values before predicting."
)

# Dynamic input fields
inputs = {}
cols = st.columns(3)

for i, feature in enumerate(features):
    with cols[i % 3]:
        bounds = FEATURE_BOUNDS.get(feature)
        if bounds:
            min_val, max_val = bounds
            inputs[feature] = st.number_input(
                label=feature,
                value=min_val,          # Default to the clinical minimum
                min_value=min_val,
                max_value=max_val,
                format="%.4f",
            )
        else:
            # Feature not in bounds dict — accept any float
            inputs[feature] = st.number_input(
                label=feature,
                value=0.0,
                format="%.4f",
            )

# ------------------ PREDICTION ------------------
if st.button("Predict"):

    # Bug #10 Fix: Warn if all inputs are still at their minimum/default (likely unfilled)
    all_defaults = all(v == FEATURE_BOUNDS.get(f, (0.0, None))[0] for f, v in inputs.items())
    if all_defaults:
        st.warning(
            "⚠️ All inputs are at their default values. "
            "Please enter real patient data for a meaningful prediction."
        )
    else:
        # Convert input to DataFrame and ensure correct column order
        input_df = pd.DataFrame([inputs])[features]

        # Scale using the pre-fitted scaler
        input_scaled = scaler.transform(input_df)

        # Predict
        prediction = model.predict(input_scaled)[0]

        # ------------------ RESULT ------------------
        st.markdown("### Result")

        disease_labels = {
            "diabetes": "Diabetes",
            "heart": "Heart Disease",
            "parkinsons": "Parkinson's Disease",
        }
        display_name = disease_labels.get(disease, disease.capitalize())

        if prediction == 1:
            st.error(f"⚠️ {display_name} Detected")
        else:
            st.success("✅ Healthy — No disease detected")

# ------------------ FOOTER ------------------
st.markdown("---")
st.caption("Built with Machine Learning + Streamlit")