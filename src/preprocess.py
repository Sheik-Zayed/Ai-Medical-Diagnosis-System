import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Columns that are identifiers or metadata — not medical features
# Bug #1 Fix: Drop 'id' (heart disease row identifier)
# Bug #2 Fix: Drop 'dataset' (hospital source column — data leakage)
_NON_FEATURE_COLS = {"name", "id", "dataset"}


def load_data(path):
    return pd.read_csv(path)


def _prepare_dataframe(df, target_column):
    cols_to_drop = [c for c in _NON_FEATURE_COLS if c in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    # Convert categorical → numeric (one-hot encoding)
    df = pd.get_dummies(df, drop_first=True)

    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y


def preprocess_data(df, target_column):
    X, y = _prepare_dataframe(df, target_column)

    # Handle missing values — fill with column mean
    X = X.fillna(X.mean(numeric_only=True))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X, X_scaled, y, scaler


def preprocess_and_split(df, target_column, test_size=0.2, random_state=42):
    X, y = _prepare_dataframe(df, target_column)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Fit imputation and scaling on training data only to prevent data leakage
    train_means = X_train.mean(numeric_only=True)
    X_train = X_train.fillna(train_means)
    X_test = X_test.fillna(train_means)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler, list(X.columns)