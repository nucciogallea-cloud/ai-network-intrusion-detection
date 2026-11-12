"""Descriptive UNSW-NB15 train/test shift audit (no model fitting or tuning).

Run from repository root:
python -m src.analyze_dataset_shift --train data/raw/UNSW_NB15_training-set.csv --test data/raw/UNSW_NB15_testing-set.csv

Output is descriptive and does NOT establish causation or select a model/threshold.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXCLUDED = {"id", "label", "attack_cat"}
EPSILON = 1e-6


def numeric_psi(train: pd.Series, test: pd.Series, bins: int = 10) -> float | None:
    """Population Stability Index with training quantile bins; indicative, not a significance test."""
    a = pd.to_numeric(train, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
    b = pd.to_numeric(test, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
    if not len(a) or not len(b):
        return None
    edges = np.unique(np.quantile(a, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 2:
        return 0.0 if np.all(b == a[0]) else None
    edges[0], edges[-1] = -np.inf, np.inf
    p, _ = np.histogram(a, bins=edges)
    q, _ = np.histogram(b, bins=edges)
    p = np.maximum(p / p.sum(), EPSILON)
    q = np.maximum(q / q.sum(), EPSILON)
    return float(np.sum((q - p) * np.log(q / p)))


def categorical_tvd(train: pd.Series, test: pd.Series) -> tuple[float, float]:
    a = train.fillna("<MISSING>").astype(str).value_counts(normalize=True)
    b = test.fillna("<MISSING>").astype(str).value_counts(normalize=True)
    all_values = a.index.union(b.index)
    distance = 0.5 * float(np.abs(a.reindex(all_values, fill_value=0) - b.reindex(all_values, fill_value=0)).sum())
    unseen = float((~test.fillna("<MISSING>").astype(str).isin(a.index)).mean())
    return distance, unseen


def audit(train_csv: Path, test_csv: Path, output_dir: Path) -> dict:
    train = pd.read_csv(train_csv)
    test = pd.read_csv(test_csv)
    for name, df in (("train", train), ("test", test)):
        if "label" not in df.columns:
            raise ValueError(f"Missing label column in {name} CSV")
    cols = sorted((set(train.columns) & set(test.columns)) - EXCLUDED)
    if not cols:
        raise ValueError("No shared features found")
    results = []
    for col in cols:
        x, y = train[col], test[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            score = numeric_psi(x, y)
            results.append({"feature": col, "type": "numeric", "shift_measure": "PSI", "shift_value": score,
                            "train_missing_pct": round(100 * float(x.isna().mean()), 3),
                            "test_missing_pct": round(100 * float(y.isna().mean()), 3),
                            "unseen_test_pct": None})
        else:
            score, unseen = categorical_tvd(x, y)
            results.append({"feature": col, "type": "categorical", "shift_measure": "TVD", "shift_value": score,
                            "train_missing_pct": round(100 * float(x.isna().mean()), 3),
                            "test_missing_pct": round(100 * float(y.isna().mean()), 3),
                            "unseen_test_pct": round(100 * unseen, 3)})

    def rate(df: pd.DataFrame) -> dict:
        vals = pd.to_numeric(df["label"], errors="coerce")
        if vals.isna().any() or not vals.isin([0, 1]).all():
            raise ValueError("Expected binary label values 0 and 1")
        return {"rows": int(len(df)), "normal_pct": round(100 * float((vals == 0).mean()), 3),
                "attack_pct": round(100 * float((vals == 1).mean()), 3)}

    output_dir.mkdir(parents=True, exist_ok=True)
    ranking = pd.DataFrame(results)
    ranking.sort_values(["shift_measure", "shift_value"], ascending=[True, False], inplace=True, na_position="last")
    ranking.to_csv(output_dir / "feature_shift.csv", index=False)

    # Inspect normal traffic separately: it contributes to false-positive rates.
    normal_train = train.loc[train["label"] == 0]
    normal_test = test.loc[test["label"] == 0]
    normal_rows = []
    for col in cols:
        x, y = normal_train[col], normal_test[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            method, score = "PSI", numeric_psi(x, y)
        else:
            method, (score, _) = "TVD", categorical_tvd(x, y)
        normal_rows.append({"feature": col, "type": "numeric" if method == "PSI" else "categorical",
                            "shift_measure": method, "shift_value": score})
    pd.DataFrame(normal_rows).sort_values(["shift_measure", "shift_value"], ascending=[True, False], na_position="last").to_csv(
        output_dir / "normal_traffic_shift.csv", index=False
    )

    summary = {"note": "Descriptive benchmark audit only. PSI/TVD measure distribution differences, not their cause; values are not directly comparable across measures.",
               "train": rate(train), "test": rate(test),
               "features_compared": len(cols),
               "files": ["feature_shift.csv", "normal_traffic_shift.csv", "dataset_shift_summary.json"]}
    (output_dir / "dataset_shift_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("\nTop 10 numeric shifts (PSI):")
    print(ranking[ranking["type"] == "numeric"][["feature", "shift_value"]].head(10).to_string(index=False))
    print("\nCategorical shifts (TVD):")
    print(ranking[ranking["type"] == "categorical"][["feature", "shift_value", "unseen_test_pct"]].to_string(index=False))
    print("\nFull results saved in", output_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("reports") / "shift")
    args = parser.parse_args()
    audit(args.train, args.test, args.output_dir)


if __name__ == "__main__":
    main()
