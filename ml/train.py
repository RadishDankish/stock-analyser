"""Walk-forward training for the quantitative prediction model."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from core.config import ROOT_DIR, get_settings
from core.utils import add_months, iso_now, json_safe
from database.db import ResearchRepository
from ml.evaluation import classification_metrics
from ml.features import DEFAULT_UNIVERSE, FEATURE_NAMES, build_dataset

def model_dir() -> Path:
    """Checkpoint folder (``ml.model_dir`` / ``EQUITY_ML_MODEL_DIR``, default ``data/models``)."""
    path = Path(get_settings().ml.model_dir)
    return path if path.is_absolute() else ROOT_DIR / path


def _make_pipeline(model_type: str) -> Pipeline:
    if model_type == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=200, learning_rate=0.05, max_depth=4, random_state=42
                    ),
                ),
            ]
        )
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
        ]
    )


def walk_forward_splits(frame: pd.DataFrame) -> list[tuple[pd.DataFrame, pd.DataFrame, int]]:
    if frame.empty:
        return []
    frame = frame.copy()
    frame["year"] = frame["as_of"].dt.year
    years = sorted(frame["year"].unique())
    splits = []
    for year in years:
        if year < years[0] + 2:
            continue
        train = frame[frame["year"] < year]
        test = frame[frame["year"] == year]
        if len(train) < 30 or len(test) < 10 or train["label"].nunique() < 2:
            continue
        splits.append((train, test, int(year)))
    return splits


def train_model(
    horizon: str = "3M",
    model_type: str = "logistic",
    tickers: Iterable[str] | None = None,
    start: date | None = None,
    end: date | None = None,
    save: bool = True,
    as_of: date | None = None,
) -> dict[str, Any]:
    months = int(horizon.upper().replace("M", ""))
    # For a historical analysis, the model must not see labels or features from
    # after the analysis date. Train only through (as_of - horizon).
    if end is None and as_of is not None:
        end = add_months(as_of, -months)
    frame = build_dataset(tickers or DEFAULT_UNIVERSE, start=start, end=end, horizon_months=months)
    if frame.empty:
        raise ValueError("No training rows could be built.")
    splits = walk_forward_splits(frame)
    fold_metrics: list[dict[str, Any]] = []
    all_true: list[int] = []
    all_probs: list[float] = []
    for train, test, year in splits:
        pipeline = _make_pipeline(model_type)
        pipeline.fit(train[FEATURE_NAMES], train["label"])
        probs = pipeline.predict_proba(test[FEATURE_NAMES])[:, 1]
        metrics = classification_metrics(test["label"].tolist(), probs.tolist())
        metrics["test_year"] = year
        metrics["train_rows"] = len(train)
        metrics["test_rows"] = len(test)
        fold_metrics.append(metrics)
        all_true.extend(test["label"].tolist())
        all_probs.extend(probs.tolist())

    final = _make_pipeline(model_type)
    final.fit(frame[FEATURE_NAMES], frame["label"])
    aggregate = classification_metrics(all_true, all_probs) if all_true else {}
    trained_through = str(frame["as_of"].max().date()) if not frame.empty else None
    # The last training row's label looks ``months`` ahead, so the model has "seen" prices
    # up to this date. It may only serve analysis dates on or after it.
    labels_through = str(add_months(frame["as_of"].max().date(), months)) if not frame.empty else None
    bundle = {
        "model": final,
        "feature_names": FEATURE_NAMES,
        "horizon": horizon,
        "model_type": model_type,
        "trained_through": trained_through,
        "labels_through": labels_through,
        "tickers": sorted(frame["ticker"].unique().tolist()),
        "data_source": get_settings().data.source,
        "metrics": {
            "walk_forward": fold_metrics,
            "aggregate": aggregate,
            "train_rows": len(frame),
            "folds": len(fold_metrics),
        },
        "trained_at": iso_now(),
    }
    result = {
        "horizon": horizon,
        "model_type": model_type,
        "rows": len(frame),
        "folds": fold_metrics,
        "aggregate": aggregate,
        "trained_through": trained_through,
        "labels_through": labels_through,
        "artifact_path": None,
    }
    if save:
        model_dir().mkdir(parents=True, exist_ok=True)
        suffix = f"_{as_of.year}" if as_of else ""
        path = model_dir() / f"model_{horizon.lower()}_{model_type}{suffix}.joblib"
        joblib.dump(bundle, path)
        result["artifact_path"] = str(path)
        ResearchRepository().save_ml_model(
            name=f"{horizon.lower()}_{model_type}{suffix}",
            trained_through=trained_through,
            metrics=json_safe(bundle["metrics"]),
            artifact_path=str(path),
        )
    return result


def labels_through(bundle: dict[str, Any]) -> date | None:
    """Last date whose price information went into the bundle's training labels.

    Older bundles have only ``trained_through`` (last feature date); add the horizon.
    """
    if bundle.get("labels_through"):
        return date.fromisoformat(bundle["labels_through"])
    if bundle.get("trained_through"):
        months = int(str(bundle.get("horizon", "3M")).upper().replace("M", ""))
        return add_months(date.fromisoformat(bundle["trained_through"]), months)
    return None


def is_safe_for(bundle: dict[str, Any], as_of: date) -> bool:
    """True if using ``bundle`` at ``as_of`` cannot leak information from after ``as_of``."""
    through = labels_through(bundle)
    return through is not None and through <= as_of


def load_bundle(
    horizon: str = "3M",
    model_type: str = "logistic",
    as_of: date | None = None,
) -> dict[str, Any] | None:
    suffix = f"_{as_of.year}" if as_of else ""
    path = model_dir() / f"model_{horizon.lower()}_{model_type}{suffix}.joblib"
    if not path.exists() and as_of is not None:
        # Fall back to the latest bundle only if it was trained strictly before
        # the analysis date; otherwise retrain.
        path = model_dir() / f"model_{horizon.lower()}_{model_type}.joblib"
        if not path.exists():
            return None
        try:
            bundle = joblib.load(path)
        except Exception:
            return None
        return bundle if is_safe_for(bundle, as_of) else None
    if not path.exists():
        return None
    try:
        bundle = joblib.load(path)
    except Exception:
        return None
    if as_of is not None and not is_safe_for(bundle, as_of):
        return None
    return bundle


def ensure_model(
    horizon: str = "3M",
    model_type: str = "logistic",
    as_of: date | None = None,
) -> dict[str, Any]:
    bundle = load_bundle(horizon, model_type, as_of=as_of)
    if bundle is not None and (as_of is None or is_safe_for(bundle, as_of)):
        return bundle
    result = train_model(
        horizon=horizon,
        model_type=model_type,
        save=True,
        as_of=as_of,
    )
    bundle = load_bundle(horizon, model_type, as_of=as_of)
    if bundle is None:
        raise RuntimeError(f"Model training failed: {json.dumps(result)[:500]}")
    return bundle
