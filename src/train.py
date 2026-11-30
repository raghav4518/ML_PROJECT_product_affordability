"""Train and evaluate the product-affordability classification models."""
from __future__ import annotations

import json
import pickle
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from affordability import TARGET_COLUMN, model_features

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "product_affordability_dataset.csv"
MODEL_PATH = ROOT / "product_affordability_model.pkl"
METRICS_PATH = ROOT / "artifacts" / "metrics.json"


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    raw = pd.read_csv(DATA_PATH)
    if TARGET_COLUMN not in raw:
        raise ValueError(f"Dataset must contain the target column '{TARGET_COLUMN}'.")

    X = model_features(raw)
    y = raw[TARGET_COLUMN]
    if y.nunique() != 2:
        raise ValueError("This project expects a binary can_buy target with two classes.")

    numerical = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_pipeline, numerical), ("cat", categorical_pipeline, categorical)]
    )

    logistic = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=2000)),
        ]
    )
    forest = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    class_weight="balanced",
                    n_jobs=-1,
                ),
            ),
        ]
    )

    print("Running 5-fold cross-validation on the training split...")
    logistic_cv = cross_val_score(logistic, X_train, y_train, cv=5, scoring="accuracy", n_jobs=-1)
    forest_cv = cross_val_score(forest, X_train, y_train, cv=5, scoring="accuracy", n_jobs=-1)

    comparison = {
        "Logistic Regression": float(logistic_cv.mean()),
        "Random Forest": float(forest_cv.mean()),
    }
    selected_name = max(comparison, key=comparison.get)
    selected_model = forest if selected_name == "Random Forest" else logistic
    selected_model.fit(X_train, y_train)

    predictions = selected_model.predict(X_test)
    classes = [int(value) for value in selected_model.classes_]
    matrix = confusion_matrix(y_test, predictions, labels=selected_model.classes_).tolist()
    metrics = {
        "dataset": {
            "rows": int(len(raw)),
            "columns": int(raw.shape[1]),
            "target": TARGET_COLUMN,
            "class_distribution": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
            "missing_values": int(raw.isna().sum().sum()),
            "duplicate_rows": int(raw.duplicated().sum()),
        },
        "split": {"train_rows": int(len(X_train)), "test_rows": int(len(X_test)), "test_size": 0.2, "random_state": 42},
        "cross_validation_accuracy_mean": comparison,
        "selected_model": selected_name,
        "test_metrics": {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "f1": float(f1_score(y_test, predictions, zero_division=0)),
            "confusion_matrix": matrix,
            "confusion_matrix_labels": classes,
            "classification_report": classification_report(y_test, predictions, output_dict=True, zero_division=0),
        },
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }

    model_package = {
        "model": selected_model,
        "model_name": selected_name,
        "features": X.columns.tolist(),
        "target": TARGET_COLUMN,
        "classes": classes,
        "sklearn_version": sklearn.__version__,
    }
    with MODEL_PATH.open("wb") as handle:
        pickle.dump(model_package, handle, protocol=pickle.HIGHEST_PROTOCOL)

    # Prove the saved artifact can be loaded and predict before reporting success.
    with MODEL_PATH.open("rb") as handle:
        reloaded = pickle.load(handle)
    smoke_prediction = reloaded["model"].predict(X_test.iloc[[0]])
    metrics["artifact_smoke_test"] = {"reload_success": True, "sample_prediction": int(smoke_prediction[0])}

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Selected model: {selected_name}")
    print(f"Cross-validation accuracy: {comparison[selected_name]:.4f}")
    print(f"Test accuracy: {metrics['test_metrics']['accuracy']:.4f}")
    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
