from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def evaluate_models(models, X_test, y_test):
    """
    Evaluate a dictionary of trained models on the test set.

    Returns a dict with accuracy, weighted F1-score, and confusion matrix for each model.
    Using weighted F1-score (instead of raw accuracy) for model selection gives a
    fairer comparison when the dataset has class imbalance.
    """
    results = {}

    for name, model in models.items():
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        cm = confusion_matrix(y_test, preds)
        # Bug #4 partial fix: weighted F1 is reported alongside accuracy
        f1 = f1_score(y_test, preds, average="weighted")

        results[name] = {
            "accuracy": acc,
            "f1_score": f1,
            "confusion_matrix": cm,
        }

    return results