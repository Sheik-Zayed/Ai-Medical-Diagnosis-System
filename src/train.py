from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


def train_models(X_train, y_train):
    # Bug #4 Fix: Add class_weight='balanced' to all models to handle class imbalance
    # (especially Parkinson's dataset: 75% positive, 25% negative)
    # Also added random_state=42 to Random Forest for reproducibility
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),
        "SVM": SVC(
            probability=True,
            class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42
        ),
    }

    trained_models = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model

    return trained_models