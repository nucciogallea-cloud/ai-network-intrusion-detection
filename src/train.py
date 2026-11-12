"""Train and evaluate a binary intrusion-detection Random Forest baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET = "label"
EXCLUDE = {"label", "attack_cat", "id"}  # avoid target leakage


def make_pipeline(X: pd.DataFrame) -> Pipeline:
    categorical = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical))
    if not transformers:
        raise ValueError("No usable input columns")
    return Pipeline([
        ("preprocess", ColumnTransformer(transformers)),
        ("model", RandomForestClassifier(
            n_estimators=150, random_state=42, n_jobs=-1, class_weight="balanced"
        )),
    ])


def prepare_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if TARGET not in frame.columns:
        raise ValueError(f"Dataset must include target column '{TARGET}'")
    X = frame.drop(columns=[c for c in EXCLUDE if c in frame.columns]).copy()
    X = X.replace([np.inf, -np.inf], np.nan)
    y = pd.to_numeric(frame[TARGET], errors="raise").astype(int)
    if not set(y.unique()).issubset({0, 1}):
        raise ValueError("Expected binary labels 0 (normal) and 1 (attack)")
    return X, y


def train_and_evaluate(train_path: Path, test_path: Path, output_dir: Path, model_dir: Path) -> dict:
    train_frame = pd.read_csv(train_path)
    test_frame = pd.read_csv(test_path)
    X_train, y_train = prepare_features(train_frame)
    X_test, y_test = prepare_features(test_frame)
    if len(y_train.unique()) != 2:
        raise ValueError("Training set needs both normal (0) and attack (1) records")
    if set(X_train.columns) != set(X_test.columns):
        raise ValueError("Training and test columns differ")
    X_test = X_test[X_train.columns]

    pipeline = make_pipeline(X_train)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    metrics = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "confusion_matrix_labels": ["normal", "attack"],
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "classification_report": classification_report(
            y_test, predictions, labels=[0, 1], target_names=["normal", "attack"],
            output_dict=True, zero_division=0,
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    joblib.dump(pipeline, model_dir / "random_forest.joblib")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    metrics = train_and_evaluate(args.train, args.test, args.reports_dir, args.models_dir)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
