"""Train an MLP intrusion detector with a validation split and a held-out test set.

Run from the project root:
python -m src.train_nn --train data/raw/UNSW_NB15_training-set.csv --test data/raw/UNSW_NB15_testing-set.csv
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
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.train import prepare_features


class IntrusionMLP(nn.Module):
    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x).squeeze(-1)


def create_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    categorical = x.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    numeric = [col for col in x.columns if col not in categorical]
    steps = []
    if numeric:
        steps.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric))
    if categorical:
        steps.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    if not steps:
        raise ValueError("No usable features found")
    return ColumnTransformer(steps, sparse_threshold=0.0)


def to_float32(value: object) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError("Preprocessing produced non-finite values")
    return arr


@torch.no_grad()
def predict_probability(model: nn.Module, features: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    loader = DataLoader(TensorDataset(torch.from_numpy(features)), batch_size=batch_size)
    parts = []
    for (batch,) in loader:
        logits = model(batch.to(device))
        parts.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(parts)


def choose_threshold(y_val: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    # Select the classification threshold on validation data ONLY.
    thresholds = np.arange(0.10, 0.901, 0.025)
    scores = [f1_score(y_val, probs >= t, zero_division=0) for t in thresholds]
    best = int(np.argmax(scores))
    return float(round(thresholds[best], 3)), float(scores[best])


def train(args: argparse.Namespace) -> dict:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"Device: {device}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    frame_train = pd.read_csv(args.train)
    frame_test = pd.read_csv(args.test)
    X_all, y_all = prepare_features(frame_train)
    X_test, y_test = prepare_features(frame_test)
    if set(X_all.columns) != set(X_test.columns):
        raise ValueError("Train/test feature columns do not match")
    X_test = X_test[X_all.columns]
    if len(np.unique(y_all)) != 2:
        raise ValueError("Training data must include normal and attack examples")

    X_train, X_val, y_train, y_val = train_test_split(
        X_all, y_all, test_size=0.20, stratify=y_all, random_state=args.seed
    )
    # Fit imputers, scalers, and encoders ONLY on the training split.
    preprocessor = create_preprocessor(X_train)
    xtr = to_float32(preprocessor.fit_transform(X_train))
    xval = to_float32(preprocessor.transform(X_val))
    xte = to_float32(preprocessor.transform(X_test))
    ytr = y_train.to_numpy(dtype=np.float32)
    yv = y_val.to_numpy(dtype=np.int64)
    yt = y_test.to_numpy(dtype=np.int64)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(xtr), torch.from_numpy(ytr)),
        batch_size=args.batch_size, shuffle=True, pin_memory=device.type == "cuda"
    )
    model = IntrusionMLP(xtr.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()
    best_loss = float("inf")
    best_state = None
    patience_left = args.patience
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(x_batch)
        train_loss = running_loss / len(xtr)
        # Validation loss: compute in batches to avoid large GPU allocations.
        model.eval()
        val_sum = 0.0
        val_loader = DataLoader(
            TensorDataset(torch.from_numpy(xval), torch.from_numpy(y_val.to_numpy(dtype=np.float32))),
            batch_size=args.batch_size
        )
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_sum += loss_fn(model(xb), yb).item() * len(xb)
        val_loss = val_sum / len(xval)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        print(f"Epoch {epoch:02d} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}", flush=True)
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = {key: val.detach().cpu().clone() for key, val in model.state_dict().items()}
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left == 0:
                print("Early stopping", flush=True)
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    val_probs = predict_probability(model, xval, device, args.batch_size)
    threshold, validation_f1 = choose_threshold(yv, val_probs)
    # Evaluate on the held-out test only after model and threshold selection.
    test_probs = predict_probability(model, xte, device, args.batch_size)
    predicted = (test_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(yt, predicted, labels=[0, 1]).ravel()
    result = {
        "model": "mlp_pytorch",
        "device": str(device),
        "train_rows": int(len(xtr)),
        "validation_rows": int(len(xval)),
        "test_rows": int(len(xte)),
        "input_features_after_encoding": int(xtr.shape[1]),
        "threshold_selected_on_validation": threshold,
        "validation_attack_f1": validation_f1,
        "confusion_matrix_labels": ["normal", "attack"],
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "classification_report": classification_report(
            yt, predicted, labels=[0, 1], target_names=["normal", "attack"],
            output_dict=True, zero_division=0
        ),
        "history": history,
    }
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    (args.reports_dir / "metrics_mlp.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    joblib.dump(preprocessor, args.models_dir / "mlp_preprocessor.joblib")
    torch.save({"state_dict": best_state, "input_features": xtr.shape[1], "threshold": threshold},
               args.models_dir / "mlp_state.pt")
    summary = {k: v for k, v in result.items() if k not in ("history",)}
    print(json.dumps(summary, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU training")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
