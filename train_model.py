"""
Trains a basic churn-prediction classifier per the SRS:
 - reads CSV (3.1.1)
 - cleans missing values / type conversions (3.1.2)
 - splits 80/20 train/test (3.1.3)
 - trains Logistic Regression (3.2.4)
 - evaluates accuracy + precision/recall/confusion matrix (3.2.5)
 - saves model + metadata to model.pkl (3.2.6)
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/dataset.csv"
MODEL_PATH = "model.pkl"

NUMERIC_FEATURES = ["age", "tenure_months", "monthly_charges"]
CATEGORICAL_FEATURES = ["contract_type"]
TARGET = "churn"


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Basic cleaning: fill missing numeric values with the column median,
    # drop any row that's missing the target label entirely.
    df = df.dropna(subset=[TARGET])
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].fillna(df[col].mode().iloc[0])

    return df


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    return pipeline


def main():
    df = load_and_clean(DATA_PATH)

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = (df[TARGET] == "Yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["No", "Yes"], output_dict=True)
    cm = confusion_matrix(y_test, y_pred).tolist()

    print(f"Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, y_pred, target_names=["No", "Yes"]))
    print("Confusion matrix (rows=actual, cols=predicted) [No, Yes]:")
    print(np.array(cm))

    metadata = {
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": cm,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    joblib.dump({"pipeline": pipeline, "metadata": metadata}, MODEL_PATH)
    print(f"Saved trained model + metadata to {MODEL_PATH}")

    with open("metrics.json", "w") as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    main()
