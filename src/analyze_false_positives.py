"""Explore false positives for the frozen UNSW-NB15 PyTorch MLP.

Run from the repository root:
 python -m src.analyze_false_positives --test data/raw/UNSW_NB15_testing-set.csv

This is a descriptive test-set diagnostic, NOT threshold selection or model tuning.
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
from sklearn.metrics import confusion_matrix

from src.train import prepare_features
from src.train_nn import IntrusionMLP, predict_probability, to_float32


def load_mlp_scores(x: pd.DataFrame, models_dir: Path, batch_size: int) -> tuple[np.ndarray, float, str]:
    processor = joblib.load(models_dir / "mlp_preprocessor.joblib")
    checkpoint = torch.load(models_dir / "mlp_state.pt", map_location="cpu", weights_only=True)
    transformed = to_float32(processor.transform(x))
    expected = int(checkpoint["input_features"])
    if transformed.shape[1] != expected:
        raise ValueError(f"Feature dimension mismatch: expected {expected}, got {transformed.shape[1]}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IntrusionMLP(expected).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    scores = predict_probability(model, transformed, device, batch_size)
    return scores, float(checkpoint["threshold"]), str(device)


def numerical_comparison(x: pd.DataFrame, fp: np.ndarray, tn: np.ndarray) -> pd.DataFrame:
    rows = []
    numeric = x.select_dtypes(include=["number", "bool"])
    for feature in numeric.columns:
        fp_vals = pd.to_numeric(numeric.loc[fp, feature], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        tn_vals = pd.to_numeric(numeric.loc[tn, feature], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if fp_vals.empty or tn_vals.empty:
            continue
        # Standardized mean difference; pooled within-group SD, not a causal importance measure.
        var_fp, var_tn = float(fp_vals.var(ddof=0)), float(tn_vals.var(ddof=0))
        pooled = np.sqrt((var_fp + var_tn) / 2.0)
        mean_fp, mean_tn = float(fp_vals.mean()), float(tn_vals.mean())
        smd = (mean_fp - mean_tn) / pooled if pooled > 0 else 0.0
        rows.append({
            "feature": feature, "fp_mean": mean_fp, "tn_mean": mean_tn,
            "fp_median": float(fp_vals.median()), "tn_median": float(tn_vals.median()),
            "standardized_mean_difference": float(smd), "abs_smd": abs(float(smd)),
            "fp_nonmissing": int(len(fp_vals)), "tn_nonmissing": int(len(tn_vals))
        })
    result = pd.DataFrame(rows)
    return result.sort_values("abs_smd", ascending=False) if not result.empty else result


def categorical_comparison(x: pd.DataFrame, fp: np.ndarray, tn: np.ndarray) -> pd.DataFrame:
    rows = []
    for feature in x.select_dtypes(include=["object", "category", "string"]).columns:
        a = x.loc[fp, feature].fillna("<MISSING>").astype(str).value_counts(normalize=True)
        b = x.loc[tn, feature].fillna("<MISSING>").astype(str).value_counts(normalize=True)
        categories = a.index.union(b.index)
        tvd = 0.5 * (a.reindex(categories, fill_value=0) - b.reindex(categories, fill_value=0)).abs().sum()
        rows.append({"feature": feature, "tvd_fp_vs_tn": float(tvd),
                     "fp_top_category": str(a.index[0]), "fp_top_category_pct": float(a.iloc[0] * 100),
                     "tn_top_category": str(b.index[0]), "tn_top_category_pct": float(b.iloc[0] * 100)})
    result = pd.DataFrame(rows)
    return result.sort_values("tvd_fp_vs_tn", ascending=False) if not result.empty else result


def plot_numeric(frame: pd.DataFrame, output: Path, top_n: int) -> None:
    fig, ax = plt.subplots(figsize=(9, max(4.0, min(top_n, len(frame)) * 0.46 + 1.4)))
    if len(frame):
        top = frame.head(top_n).iloc[::-1]
        ax.barh(top["feature"], top["abs_smd"])
        ax.set_xlabel("Absolute standardized mean difference (FP vs TN)")
        ax.set_title("Normal test traffic: false positives vs true negatives")
    else:
        ax.text(.5, .5, "No numeric comparison available", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--models-dir", default=Path("models"), type=Path)
    parser.add_argument("--output-dir", default=Path("reports/errors"), type=Path)
    parser.add_argument("--batch-size", default=512, type=int)
    parser.add_argument("--top-n", default=15, type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or args.top_n < 1:
        parser.error("--batch-size and --top-n must be positive")

    x, y = prepare_features(pd.read_csv(args.test))
    y_array = y.to_numpy(dtype=int)
    if not np.isin(y_array, [0, 1]).all():
        raise ValueError("Expected binary 0/1 labels")
    probabilities, threshold, device = load_mlp_scores(x, args.models_dir, args.batch_size)
    predicted = probabilities >= threshold
    fp = (y_array == 0) & predicted
    tn = (y_array == 0) & ~predicted
    tp = (y_array == 1) & predicted
    fn = (y_array == 1) & ~predicted
    tn_n, fp_n, fn_n, tp_n = confusion_matrix(y_array, predicted.astype(int), labels=[0, 1]).ravel()
    assert (int(fp.sum()), int(tn.sum()), int(tp.sum()), int(fn.sum())) == (fp_n, tn_n, tp_n, fn_n)
    if not fp.any() or not tn.any():
        raise ValueError("Need both false positives and true negatives for this analysis")

    numeric = numerical_comparison(x, fp, tn)
    categorical = categorical_comparison(x, fp, tn)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    numeric.to_csv(args.output_dir / "numeric_fp_vs_tn.csv", index=False)
    categorical.to_csv(args.output_dir / "categorical_fp_vs_tn.csv", index=False)
    plot_numeric(numeric, args.output_dir / "feature_comparison.png", args.top_n)

    summary = {
        "warning": "Exploratory diagnostic on an ALREADY INSPECTED test set. Do not select features, thresholds or hyperparameters here and report re-tested performance as independent.",
        "device": device, "threshold_from_original_checkpoint": threshold,
        "test_rows": int(len(x)), "normal_test_rows": int((y_array == 0).sum()),
        "true_negatives": int(tn_n), "false_positives": int(fp_n),
        "true_positives": int(tp_n), "false_negatives": int(fn_n),
        "false_positive_rate": float(fp_n / (fp_n + tn_n)),
        "top_numeric_fp_vs_tn": numeric[["feature", "standardized_mean_difference"]].head(10).to_dict("records") if len(numeric) else [],
        "categorical_fp_vs_tn": categorical.to_dict("records") if len(categorical) else [],
        "files": ["numeric_fp_vs_tn.csv", "categorical_fp_vs_tn.csv", "feature_comparison.png", "false_positive_summary.json"],
    }
    (args.output_dir / "false_positive_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
