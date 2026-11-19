"""Small CPU-only tests; no UNSW-NB15 files or pretrained checkpoints required."""

import numpy as np
import pandas as pd
import pytest
import torch

from src.train import prepare_features
from src.train_nn import (
    IntrusionMLP,
    choose_threshold,
    create_preprocessor,
    predict_probability,
    to_float32,
)
from src.optimize_threshold import select_threshold


def test_prepare_features_excludes_leakage_columns():
    frame = pd.DataFrame({
        "id": [1, 2], "attack_cat": ["Normal", "Generic"],
        "proto": ["tcp", "udp"], "label": [0, 1],
    })
    features, labels = prepare_features(frame)
    assert list(features.columns) == ["proto"]
    assert labels.tolist() == [0, 1]


def test_preprocessor_handles_missing_and_unseen_categories():
    train = pd.DataFrame({
        "duration": [1.0, np.nan, 3.0, 5.0],
        "proto": ["tcp", "udp", "tcp", "udp"],
    })
    validation = pd.DataFrame({
        "duration": [np.nan, 2.0],
        "proto": ["icmp", "tcp"],  # unseen category must not crash
    })
    preprocessor = create_preprocessor(train)
    fitted = to_float32(preprocessor.fit_transform(train))
    encoded = to_float32(preprocessor.transform(validation))
    assert fitted.shape == (4, 3)  # numeric + two training categories
    assert encoded.shape == (2, 3)
    assert np.isfinite(encoded).all()
    np.testing.assert_allclose(encoded[0, -2:], [0.0, 0.0])


def test_mlp_outputs_one_logit_per_sample():
    model = IntrusionMLP(n_features=5)
    model.eval()
    with torch.no_grad():
        logits = model(torch.randn(4, 5))
    assert logits.shape == (4,)
    assert torch.isfinite(logits).all().item()


def test_predict_probability_cpu_batched():
    torch.manual_seed(42)
    model = IntrusionMLP(n_features=3)
    features = np.zeros((7, 3), dtype=np.float32)
    probs = predict_probability(model, features, torch.device("cpu"), batch_size=2)
    assert probs.shape == (7,)
    assert np.isfinite(probs).all()
    assert ((probs >= 0) & (probs <= 1)).all()
    np.testing.assert_allclose(probs, np.repeat(probs[0], len(probs)), atol=1e-6)


def test_choose_threshold_returns_valid_f1():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    threshold, f1 = choose_threshold(labels, scores)
    assert 0.1 <= threshold <= 0.9
    assert f1 == pytest.approx(1.0)


def test_constrained_threshold_meets_recall():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.8, 0.9])
    winner, candidates = select_threshold(labels, scores, min_recall=1.0)
    assert candidates
    assert winner["recall_attacks"] == pytest.approx(1.0)
    assert winner["false_positive_rate"] == pytest.approx(0.0)


def test_constrained_threshold_rejects_invalid_recall():
    with pytest.raises(ValueError, match="min-recall"):
        select_threshold(np.array([0, 1]), np.array([0.1, 0.9]), min_recall=1.2)


def test_to_float32_rejects_nonfinite_values():
    with pytest.raises(ValueError, match="non-finite"):
        to_float32(np.array([[1.0, np.inf]]))
