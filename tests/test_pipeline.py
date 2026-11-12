import pandas as pd
import pytest

from src.train import make_pipeline, prepare_features


def test_label_leakage_columns_are_excluded():
    df = pd.DataFrame({
        "id": [1, 2, 3, 4],
        "dur": [1.0, 2.0, 3.0, 4.0],
        "proto": ["tcp", "udp", "tcp", "udp"],
        "attack_cat": ["Normal", "DoS", "Normal", "DoS"],
        "label": [0, 1, 0, 1],
    })
    X, y = prepare_features(df)
    assert list(X.columns) == ["dur", "proto"]
    assert y.tolist() == [0, 1, 0, 1]
    model = make_pipeline(X)
    model.fit(X, y)
    assert len(model.predict(X)) == 4


def test_missing_target_fails():
    with pytest.raises(ValueError, match="label"):
        prepare_features(pd.DataFrame({"dur": [1, 2]}))
