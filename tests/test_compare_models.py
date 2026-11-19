"""Small tests requiring no UNSW-NB15 dataset or GPU."""
import numpy as np
import pytest
from src.compare_models import select_threshold, evaluate


def test_select_threshold_respects_recall_and_minimizes_fpr():
    y = np.array([0, 0, 1, 1, 1, 0])
    p = np.array([.10, .45, .40, .70, .80, .20])
    threshold = select_threshold(y, p, minimum_recall=2 / 3)
    assert threshold == pytest.approx(.7)
    result = evaluate(y, p, threshold)
    assert result["recall_attacks"] >= 2 / 3
    assert result["false_positive_rate"] == 0.0


def test_select_threshold_rejects_invalid_recall():
    with pytest.raises(ValueError):
        select_threshold(np.array([0, 1]), np.array([.1, .9]), 1.3)
