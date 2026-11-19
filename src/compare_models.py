"""Matched development-set comparison of Random Forest and PyTorch MLP.

Run from the project root:
python -m src.compare_models --train data/raw/UNSW_NB15_training-set.csv

IMPORTANT: This script never reads the official test set. All outputs are
validation/development metrics, NOT an independent final test evaluation.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.train import make_pipeline, prepare_features
from src.train_nn import (
    IntrusionMLP, create_preprocessor, predict_probability, to_float32,
)


def select_threshold(y: np.ndarray, scores: np.ndarray, minimum_recall: float = 0.95):
    """Select minimum-FPR threshold subject to recall >= minimum_recall.

    Operates only on the development/validation data. Returns None if no
    candidate meets the required recall; this cannot happen for threshold 0
    when finite scores are in [0, 1] and positive cases exist.
    """
    if not 0.0 < minimum_recall <= 1.0:
        raise ValueError("minimum_recall must be in (0, 1]")
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(y) != len(scores) or len(y) == 0 or not np.isfinite(scores).all():
        raise ValueError("Invalid labels or scores")
    if set(np.unique(y)) != {0, 1} or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Expected two classes and probabilities in [0, 1]")
    # O(n log n): sort once, evaluate cumulative TP/FP at each distinct score.
    # Include threshold 0, which predicts all samples positive.
    order = np.argsort(-scores, kind="mergesort")
    ordered_scores = scores[order]
    ordered_positive = y[order] == 1
    cum_tp = np.cumsum(ordered_positive)
    cum_fp = np.cumsum(~ordered_positive)
    group_ends = np.r_[np.where(np.diff(ordered_scores) != 0)[0], len(scores) - 1]
    candidate_thresholds = ordered_scores[group_ends]
    recalls = cum_tp[group_ends] / np.sum(y == 1)
    fprs = cum_fp[group_ends] / np.sum(y == 0)
    valid = np.flatnonzero(recalls >= minimum_recall)
    if len(valid) == 0:
        raise ValueError("No feasible threshold")
    # Choose lowest FPR, then highest recall; tied counts favor higher threshold.
    best = min(valid, key=lambda i: (fprs[i], -recalls[i], -candidate_thresholds[i]))
    return float(candidate_thresholds[best])


def evaluate(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    report = classification_report(
        y, pred, labels=[0, 1], target_names=["normal", "attack"],
        output_dict=True, zero_division=0,
    )
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "accuracy": float(report["accuracy"]),
        "precision_attacks": float(report["attack"]["precision"]),
        "recall_attacks": float(report["attack"]["recall"]),
        "f1_attacks": float(report["attack"]["f1-score"]),
        "false_positive_rate": float(fp / (fp + tn)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def fit_mlp(xtr, ytr, xval, yval, device, seed, epochs, batch_size, patience):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = IntrusionMLP(xtr.shape[1]).to(device)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(xtr), torch.from_numpy(ytr.astype(np.float32))),
        batch_size=batch_size, shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(xval), torch.from_numpy(yval.astype(np.float32))),
        batch_size=batch_size,
    )
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_loss = float("inf")
    best_state = None
    patience_remaining = patience
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_total = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_total += loss.item() * len(xb)
        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_total += loss_fn(model(xb), yb).item() * len(xb)
        val_loss = val_total / len(yval)
        history.append({"epoch": epoch, "train_loss": train_total / len(ytr), "val_loss": val_loss})
        print(f"Epoch {epoch:02d}: train_loss={history[-1]['train_loss']:.4f}, val_loss={val_loss:.4f}", flush=True)
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_remaining = patience
        else:
            patience_remaining -= 1
            if patience_remaining <= 0:
                print("Early stopping", flush=True)
                break
    if best_state is None:
        raise RuntimeError("No best checkpoint")
    model.load_state_dict(best_state)
    return model, best_state, history


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    df = pd.read_csv(args.train)
    X, y = prepare_features(df)
    if set(y.unique()) != {0, 1}:
        raise ValueError("Training CSV must contain both classes")
    # Three-way split entirely within the official TRAINING CSV:
    # 70% fitting / 15% model selection / 15% untouched development evaluation.
    xtr, xtemp, ytr, ytemp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=args.seed,
    )
    xval, xeval, yval, yeval = train_test_split(
        xtemp, ytemp, test_size=0.50, stratify=ytemp, random_state=args.seed,
    )
    selection_labels = yval.to_numpy(dtype=int)
    eval_labels = yeval.to_numpy(dtype=int)
    print(f"Fit: {len(xtr)}; selection: {len(xval)}; development evaluation: {len(xeval)}", flush=True)
    print("Training Random Forest on CPU ...", flush=True)
    rf = make_pipeline(xtr)
    rf.fit(xtr, ytr)
    rf_selection_probs = rf.predict_proba(xval)[:, list(rf.classes_).index(1)]
    rf_eval_probs = rf.predict_proba(xeval)[:, list(rf.classes_).index(1)]

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Training MLP on {device} ...", flush=True)
    preprocessor = create_preprocessor(xtr)
    a = to_float32(preprocessor.fit_transform(xtr))
    b = to_float32(preprocessor.transform(xval))
    c = to_float32(preprocessor.transform(xeval))
    mlp, state, history = fit_mlp(
        a, ytr.to_numpy(), b, selection_labels, device,
        args.seed, args.epochs, args.batch_size, args.patience,
    )
    mlp_selection_probs = predict_probability(mlp, b, device, args.batch_size)
    mlp_eval_probs = predict_probability(mlp, c, device, args.batch_size)

    result = {
        "evaluation_type": "internal_development_evaluation",
        "warning": "Internal development evaluation only, never the official test CSV. Earlier exploratory analysis of the official test set limits claims of a fresh external benchmark.",
        "test_set_used": False,
        "random_seed": args.seed,
        "training_rows": len(xtr),
        "selection_rows": len(xval),
        "development_evaluation_rows": len(xeval),
        "minimum_recall": args.min_recall,
        "device_mlp": str(device),
        "models": {},
        "mlp_history": history,
    }
    for name, selection_probs, evaluation_probs in (
        ("random_forest", rf_selection_probs, rf_eval_probs),
        ("mlp_pytorch", mlp_selection_probs, mlp_eval_probs),
    ):
        t = select_threshold(selection_labels, selection_probs, args.min_recall)
        result["models"][name] = {
            "selection_metrics": evaluate(selection_labels, selection_probs, t),
            "development_evaluation_metrics": evaluate(eval_labels, evaluation_probs, t),
        }
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "development_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    # Artifacts saved for future demo, distinct from existing model files.
    args.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf, args.models_dir / "rf_development.joblib")
    joblib.dump(preprocessor, args.models_dir / "mlp_preprocessor_development.joblib")
    torch.save({"state_dict": state, "input_features": a.shape[1], "threshold": result["models"]["mlp_pytorch"]["selection_metrics"]["threshold"]}, args.models_dir / "mlp_development.pt")
    print(json.dumps({k: v for k, v in result.items() if k != "mlp_history"}, indent=2))
    print(f"Report saved: {out / 'development_comparison.json'}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--min-recall", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--output-dir", type=Path, default=Path("reports/unified"))
    p.add_argument("--models-dir", type=Path, default=Path("models/unified"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
