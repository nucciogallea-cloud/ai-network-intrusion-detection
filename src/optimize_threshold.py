"""Choose an MLP operating threshold on the original validation split only.

Run from the project root:
python -m src.optimize_threshold --train data/raw/UNSW_NB15_training-set.csv --min-recall 0.95

Requires the saved MLP checkpoint and preprocessing from src.train_nn.
Does not read the test dataset or overwrite the saved model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score
from sklearn.model_selection import train_test_split

from src.train import prepare_features
from src.train_nn import IntrusionMLP, predict_probability, to_float32


def metrics_at_threshold(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 6),
        "recall_attacks": float(tp / (tp + fn)) if tp + fn else 0.0,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else 0.0,
        "precision_attacks": float(precision_score(y, predicted, zero_division=0)),
        "f1_attacks": float(f1_score(y, predicted, zero_division=0)),
        "true_positives": int(tp),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
    }


def select_threshold(y: np.ndarray, scores: np.ndarray, min_recall: float) -> tuple[dict, list[dict]]:
    if not 0 < min_recall <= 1:
        raise ValueError("--min-recall must be in (0, 1]")
    # Same evenly spaced grid used for plotting; selection uses validation data only.
    thresholds = np.round(np.arange(0.05, 0.951, 0.005), 3)
    candidates = [metrics_at_threshold(y, scores, float(t)) for t in thresholds]
    feasible = [row for row in candidates if row["recall_attacks"] >= min_recall]
    if not feasible:
        raise ValueError("No threshold in the search grid satisfies the recall constraint")
    # Lowest validation FPR; break ties by higher recall, then lower threshold.
    winner = min(feasible, key=lambda row: (row["false_positive_rate"], -row["recall_attacks"], row["threshold"]))
    return winner, candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path, default=Path("reports/threshold_selection_validation.json"))
    parser.add_argument("--min-recall", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42, help="Must match original MLP training seed")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    x_all, y_all = prepare_features(pd.read_csv(args.train))
    _, x_val, _, y_val = train_test_split(
        x_all, y_all, test_size=0.20, stratify=y_all, random_state=args.seed
    )
    preprocessor = joblib.load(args.models_dir / "mlp_preprocessor.joblib")
    checkpoint = torch.load(args.models_dir / "mlp_state.pt", map_location="cpu", weights_only=True)
    x_val_array = to_float32(preprocessor.transform(x_val))
    if x_val_array.shape[1] != int(checkpoint["input_features"]):
        raise ValueError("Encoded feature count differs from the checkpoint")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IntrusionMLP(x_val_array.shape[1]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    scores = predict_probability(model, x_val_array, device, args.batch_size)
    y = y_val.to_numpy(dtype=np.int64)
    best, _ = select_threshold(y, scores, args.min_recall)
    old_threshold = float(checkpoint["threshold"])
    result = {
        "dataset_split": "Original training CSV, stratified 20% validation split",
        "random_state": args.seed,
        "validation_rows": len(y),
        "inference_device": str(device),
        "selection_rule": "minimize validation FPR subject to attack recall >= min_recall",
        "minimum_recall": args.min_recall,
        "original_threshold_validation": metrics_at_threshold(y, scores, old_threshold),
        "new_threshold_validation": best,
        "warning": "Validation-only comparison. The original test set has already been evaluated, so subsequent test comparisons are exploratory, not a fresh unbiased final evaluation.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
