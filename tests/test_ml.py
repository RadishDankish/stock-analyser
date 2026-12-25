from datetime import date

import joblib
import numpy as np
import pandas as pd

from ml import predict as predict_module
from ml.features import FEATURE_NAMES, build_dataset, features_for
from ml.predict import predict, select_bundle
from ml.train import is_safe_for, labels_through


class FixedModel:
    """Picklable stand-in for a trained estimator."""

    def __init__(self, probability: float) -> None:
        self.probability = probability

    def predict_proba(self, rows):
        return np.array([[1 - self.probability, self.probability]] * len(rows))


def _save(path, probability, labels_end, source="synthetic", horizon="3M"):
    joblib.dump(
        {
            "model": FixedModel(probability),
            "feature_names": FEATURE_NAMES,
            "horizon": horizon,
            "model_type": "logistic",
            "trained_through": None,
            "labels_through": labels_end,
            "data_source": source,
        },
        path,
    )


def test_feature_vector():
    features = features_for("AAPL", date(2023, 6, 30))
    assert set(features) == set(FEATURE_NAMES)
    assert features["momentum_6m"] is not None
    assert features["revenue_growth"] is not None


def test_ml_is_a_placeholder_when_no_checkpoint_exists():
    # conftest points EQUITY_ML_MODEL_DIR at an empty temp folder.
    prediction = predict("AAPL", date(2024, 6, 30))
    assert prediction.is_placeholder is True
    assert prediction.model == "placeholder (untrained)"
    assert prediction.positive_return_probability == 0.5
    assert prediction.trained_through is None
    assert "no trained checkpoint" in prediction.notes


def test_labels_through_adds_horizon_for_old_bundles():
    # core.utils.add_months caps the day at 28, the same rule the backtest labels use.
    assert labels_through({"trained_through": "2024-09-30", "horizon": "3M"}) == date(2024, 12, 28)
    assert labels_through({"labels_through": "2024-12-28"}) == date(2024, 12, 28)
    assert is_safe_for({"labels_through": "2024-12-28"}, date(2024, 12, 28))
    assert not is_safe_for({"labels_through": "2024-12-28"}, date(2024, 12, 27))


def test_select_bundle_picks_newest_safe_checkpoint(tmp_path):
    _save(tmp_path / "model_3m_logistic_2022.joblib", 0.2, "2021-12-28")
    _save(tmp_path / "model_3m_logistic_2023.joblib", 0.3, "2022-12-28")
    _save(tmp_path / "model_3m_logistic.joblib", 0.9, "2026-09-28")

    bundle, path, reason = select_bundle(date(2023, 6, 30), "3M", "logistic", model_dir=tmp_path)
    assert reason == "ok" and path.endswith("model_3m_logistic_2023.joblib")
    assert bundle["model"].probability == 0.3

    bundle, _, reason = select_bundle(date(2021, 6, 30), "3M", "logistic", model_dir=tmp_path)
    assert bundle is None and "look-ahead" in reason


def test_select_bundle_skips_other_data_sources_and_horizons(tmp_path):
    _save(tmp_path / "model_3m_logistic.joblib", 0.9, "2020-01-01", source="local")
    _save(tmp_path / "model_3m_logistic_x.joblib", 0.9, "2020-01-01", horizon="6M")
    bundle, _, reason = select_bundle(date(2024, 6, 30), "3M", "logistic", model_dir=tmp_path)
    assert bundle is None
    assert "trained on local" in reason


def test_predict_uses_safe_checkpoint(tmp_path, monkeypatch):
    _save(tmp_path / "model_3m_logistic_2024.joblib", 0.7, "2023-12-28")
    monkeypatch.setattr(predict_module, "default_model_dir", lambda: tmp_path)
    prediction = predict("AAPL", date(2024, 6, 30))
    assert prediction.is_placeholder is False
    assert prediction.positive_return_probability == 0.7
    assert "model_3m_logistic_2024.joblib" in prediction.notes


def test_build_dataset_labels_are_forward():
    frame = build_dataset(["AAPL", "MSFT"], start=date(2022, 3, 31), end=date(2023, 12, 31), horizon_months=3)
    assert not frame.empty
    assert {"label", "forward_return"}.issubset(frame.columns)
    assert set(frame["label"].unique()).issubset({0, 1})
    assert frame["as_of"].max() <= pd.Timestamp("2023-12-31")
