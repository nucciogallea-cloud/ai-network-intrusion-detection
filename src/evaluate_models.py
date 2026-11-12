"""Compare saved UNSW-NB15 models without retraining or tuning on test.

From repository root:
 python -m src.evaluate_models --train data/raw/UNSW_NB15_training-set.csv --test data/raw/UNSW_NB15_testing-set.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
    average_precision_score, roc_auc_score, confusion_matrix,
)
from sklearn.model_selection import train_test_split

from src.train import prepare_features
from src.train_nn import IntrusionMLP, predict_probability, to_float32


def load_data(train_path: Path, test_path: Path, seed: int):
    X_all, y_all = prepare_features(pd.read_csv(train_path))
    X_test, y_test = prepare_features(pd.read_csv(test_path))
    if set(X_all.columns) != set(X_test.columns):
        raise ValueError("Training and test features differ")
    X_test = X_test[X_all.columns]
    # Reproduce the validation rows used when training the MLP (default seed 42).
    _, X_val, _, y_val = train_test_split(
        X_all, y_all, test_size=0.20, stratify=y_all, random_state=seed
    )
    return X_val, y_val.to_numpy(dtype=int), X_test, y_test.to_numpy(dtype=int)


def get_mlp_scores(X_val, X_test, models_dir: Path, batch_size: int):
    preprocessor = joblib.load(models_dir / "mlp_preprocessor.joblib")
    # weights_only=True prevents arbitrary pickle objects in torch checkpoint.
    checkpoint = torch.load(models_dir / "mlp_state.pt", map_location="cpu", weights_only=True)
    xv = to_float32(preprocessor.transform(X_val))
    xt = to_float32(preprocessor.transform(X_test))
    if xv.shape[1] != int(checkpoint["input_features"]) or xt.shape[1] != xv.shape[1]:
        raise ValueError("MLP feature dimensionality mismatch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IntrusionMLP(xv.shape[1]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    val_prob = predict_probability(model, xv, device, batch_size)
    test_prob = predict_probability(model, xt, device, batch_size)
    return val_prob, test_prob, float(checkpoint["threshold"]), str(device)


def save_line_plot(path, x, y1, y2):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x, y1, label="Recall attacchi")
    ax.plot(x, y2, label="False positive rate")
    ax.set(xlabel="Soglia MLP", ylabel="Valore", title="Soglia vs metriche — solo validazione", ylim=(-0.03, 1.03))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--test", type=Path, required=True)
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--output-dir", type=Path, default=Path("reports/figures"))
    p.add_argument("--seed", type=int, default=42, help="Must match MLP training seed")
    p.add_argument("--batch-size", type=int, default=512)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    X_val, y_val, X_test, y_test = load_data(args.train, args.test, args.seed)
    rf = joblib.load(args.models_dir / "random_forest.joblib")
    rf_score = rf.predict_proba(X_test)[:, list(rf.classes_).index(1)]
    mlp_val, mlp_test, selected_threshold, device = get_mlp_scores(
        X_val, X_test, args.models_dir, args.batch_size
    )
    scores = {"Random Forest": rf_score, "MLP PyTorch": mlp_test}

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, score in scores.items():
        RocCurveDisplay.from_predictions(y_test, score, name=name, ax=ax)
    ax.set_title("ROC — test set (descrittivo)")
    fig.tight_layout()
    fig.savefig(args.output_dir / "roc_test.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, score in scores.items():
        PrecisionRecallDisplay.from_predictions(y_test, score, name=name, ax=ax)
    ax.set_title("Precision–Recall — test set (descrittivo)")
    fig.tight_layout()
    fig.savefig(args.output_dir / "precision_recall_test.png", dpi=170)
    plt.close(fig)

    # Test-set charts describe fixed models. Never use these curves to choose thresholds.
    thresholds = np.arange(0.05, 0.951, 0.025)
    recalls, fprs = [], []
    for threshold in thresholds:
        tn, fp, fn, tp = confusion_matrix(y_val, mlp_val >= threshold, labels=[0, 1]).ravel()
        recalls.append(tp / (tp + fn) if tp + fn else 0.0)
        fprs.append(fp / (fp + tn) if fp + tn else 0.0)
    save_line_plot(args.output_dir / "mlp_threshold_validation.png", thresholds, recalls, fprs)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, prediction) in zip(axes, [
        ("Random Forest", rf.predict(X_test)),
        ("MLP PyTorch", mlp_test >= selected_threshold),
    ]):
        ConfusionMatrixDisplay.from_predictions(
            y_test, prediction, labels=[0, 1], display_labels=["Normal", "Attack"],
            cmap="Blues", colorbar=False, ax=ax
        )
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(args.output_dir / "confusion_matrices_test.png", dpi=170)
    plt.close(fig)

    summary = {
        "note": "Test metrics describe fixed saved models; no threshold was selected on test.",
        "mlp_inference_device": device,
        "mlp_selected_threshold_from_training_checkpoint": selected_threshold,
        "test_roc_auc": {name: float(roc_auc_score(y_test, score)) for name, score in scores.items()},
        "test_average_precision": {
            name: float(average_precision_score(y_test, score)) for name, score in scores.items()
        },
        "figures": ["roc_test.png", "precision_recall_test.png", "mlp_threshold_validation.png", "confusion_matrices_test.png"],
    }
    (args.output_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
