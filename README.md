# AI Medical Diagnosis System

An interactive machine learning web application built with **Python**, **scikit-learn**, and **Streamlit** to predict disease risk across three medical conditions: **Diabetes**, **Heart Disease**, and **Parkinson's Disease**.

---

## Table of Contents
- [Features](#features)
- [Datasets & Model Performance](#datasets--model-performance)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Installation & Setup](#installation--setup)
- [Usage](#usage)
- [Dataset Attribution](#dataset-attribution)
- [Medical Disclaimer](#medical-disclaimer)

---

## Features
- **Multi-Disease Prediction:** Switch between **Diabetes**, **Heart Disease**, and **Parkinson's Disease** from the sidebar.
- **Leak-Free ML Pipeline:** Stratified train/test splitting before numeric imputation and feature scaling, with balanced class weights (`class_weight="balanced"`) and weighted F1-score model selection.
- **Dynamic Clinical Input Form:** Automatically renders a 3-column input layout matching the selected model's trained features.
- **Input Validation & Safety Guard:** Enforces clinical min/max bounds (`FEATURE_BOUNDS`) on known numeric metrics and prevents meaningless predictions when all inputs remain at their default minimum values.
- **Model Transparency:** Displays the selected algorithm, test accuracy (`%`), and weighted F1-score (`%`) in the sidebar.

---

## Datasets & Model Performance

All models are trained and evaluated using an 80/20 stratified train/test split (`random_state=42`) comparing **Logistic Regression**, **Support Vector Machine (SVM)**, and **Random Forest**, selecting the best performer by **weighted F1-score**:

| Disease | Dataset File | Samples | Features Used | Best Model | Test Accuracy | Weighted F1-Score |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **Diabetes** | `data/diabetes.csv` | 768 | 8 | SVM | 73.4% | 73.9% |
| **Heart Disease** | `data/heart_disease_uci.csv` | 920 | 18 | SVM | 85.9% | 85.7% |
| **Parkinson's Disease** | `data/parkinsons.csv` | 195 | 22 | Random Forest | 89.7% | 90.0% |

*Note: Physiologically impossible `0` values in Diabetes (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) are treated as missing (`NaN`) and imputed from the training split. Heart Disease target `num` is binarized (`0` = no disease, `> 0` = disease present).*

---

## Tech Stack
- **Language:** Python 3.11+
- **Web Framework:** Streamlit
- **Machine Learning & Preprocessing:** scikit-learn (`LogisticRegression`, `SVC`, `RandomForestClassifier`, `StandardScaler`, `train_test_split`, `accuracy_score`, `f1_score`, `confusion_matrix`)
- **Data Processing:** pandas, NumPy
- **Model Serialization:** `pickle`
- **Additional Dependencies (`requirements.txt`):** `matplotlib`, `seaborn`, `shap`, `plotly` *(included for future visualization and explainability extensions)*

---

## Project Structure

```text
Ai-Medical-Diagnosis-System/
├── .gitignore                  # Excludes venv/, __pycache__/, models/*.pkl, checkpoints, IDE files
├── README.md                   # Project documentation
├── requirements.txt            # Python package requirements
├── app.py                      # Streamlit web application for live disease prediction
├── run_training.py             # End-to-end multi-disease training script -> models/trained_models.pkl
├── test.py                     # Standalone Parkinson's training script -> models/parkinsons_model.pkl
├── test_model.py               # Smoke test script for models/parkinsons_model.pkl
├── data/
│   ├── diabetes.csv            # Pima Indians Diabetes dataset
│   ├── heart_disease_uci.csv   # UCI Heart Disease dataset
│   └── parkinsons.csv          # UCI Parkinson's voice-measurement dataset
├── models/                     # Generated after training (excluded from Git via .gitignore)
│   ├── trained_models.pkl      # Dict of best model, scaler, metrics, and features per disease
│   └── parkinsons_model.pkl    # Standalone Parkinson's model dictionary saved by test.py
├── notebooks/
│   └── training.ipynb          # Experimental Parkinson's training notebook -> models/parkinsons_notebook_model.pkl
└── src/
    ├── __init__.py
    ├── preprocess.py           # Drops {"name", "id", "dataset"}, encodes categoricals, preprocess_and_split()
    ├── train.py                # Trains Logistic Regression, SVM, and Random Forest (class_weight="balanced")
    └── evaluate.py             # Computes accuracy, weighted F1-score, and confusion matrix
```

---

## How It Works

1. **Training Pipeline (`run_training.py`):**
   - Loads each dataset via `src/preprocess.py`.
   - Applies disease-specific cleaning (binarizing `num` for Heart Disease; converting impossible `0`s to `NaN` for Diabetes).
   - Calls `preprocess_and_split(...)` to drop non-feature identifiers/leakage columns (`{"name", "id", "dataset"}`), one-hot encode categorical variables (`pd.get_dummies(..., drop_first=True)`), perform a stratified 80/20 split, impute missing values using **training-set means only**, and fit `StandardScaler` on the training split.
   - Trains all three classifiers via `src/train.py`, evaluates them via `src/evaluate.py`, picks the highest weighted F1-score model, and writes the artifacts to `models/trained_models.pkl`.
2. **Inference Flow (`app.py`):**
   - Loads `models/trained_models.pkl` once using `@st.cache_resource`.
   - Renders numeric inputs with clinical bounds for the selected disease.
   - Checks that inputs are not all left at their default minimum values, aligns the DataFrame to the saved feature order, scales with the saved `StandardScaler`, runs `model.predict(...)`, and displays the prediction result.

---

## Installation & Setup

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd Ai-Medical-Diagnosis-System
```

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Usage

> **Important (First-Time Setup):** Because `.gitignore` excludes `models/*.pkl`, a freshly cloned repository does **not** include pre-trained `.pkl` model files. **You must run `run_training.py` before launching the Streamlit app.**

### 1. Train All Multi-Disease Models
Run from the project root directory (`Ai-Medical-Diagnosis-System/`):
```bash
python run_training.py
```
This trains and saves `models/trained_models.pkl`.

### 2. Launch the Web Application
```bash
streamlit run app.py
```
Open the local URL shown in your terminal (typically `http://localhost:8501`).

### 3. Standalone Parkinson's Scripts (Optional)
Train and test the standalone Parkinson's model separately:
```bash
python test.py
python test_model.py
```

---

## Dataset Attribution
- **Diabetes:** Pima Indians Diabetes Database (National Institute of Diabetes and Digestive and Kidney Diseases).
- **Heart Disease:** UCI Heart Disease Dataset (Cleveland, Hungary, Switzerland, and VA Long Beach cohorts).
- **Parkinson's Disease:** UCI Parkinson's Disease Voice Measurements Dataset (Max Little, University of Oxford).

---

## Medical Disclaimer
This application is intended strictly for **educational and research purposes**. Predictions generated by machine learning models are not clinical diagnoses and must not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider regarding medical conditions.
