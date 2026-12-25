"""ML prediction interface.

Checkpoints live in ``data/models/`` (written by ``scripts/train_ml.py``). For each
analysis date the newest checkpoint that is **safe** for that date is used: its training
labels must end on or before the analysis date (``ml.train.is_safe_for``), so a
historical prediction never uses outcomes from after the date it is made for.
``ml.artifact_path`` / ``EQUITY_ML_ARTIFACT`` adds one more candidate (e.g. a model
trained elsewhere). If no safe checkpoint exists, an explicit **placeholder**
(probability 0.5, ``is_placeholder=True``) is returned with the reason.
"""

from __future__ import annotations

import joblib
from datetime import date
from pathlib import Path

from core.config import ROOT_DIR, get_settings
from core.schemas import MLPrediction
from database.db import ResearchRepository
from ml.features import features_for
from ml.train import ensure_model, is_safe_for, labels_through, model_dir as default_model_dir

import pandas as pd


def _artifact_path(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = ROOT_DIR / path
    return path


_bundle_cache: dict[tuple[str, float], dict] = {}


def _load(path: Path) -> dict | None:
    key = (str(path), path.stat().st_mtime)
    if key not in _bundle_cache:
        try:
            _bundle_cache[key] = joblib.load(path)
        except Exception:
            return None
    return _bundle_cache[key]


def select_bundle(
    as_of: date,
    horizon: str,
    model_type: str,
    artifact: Path | None = None,
    model_dir: Path | None = None,
) -> tuple[dict | None, str | None, str]:
    """Pick the newest checkpoint whose labels end on or before ``as_of``.

    Returns ``(bundle, path, reason)``; ``bundle`` is None when nothing is safe.
    """
    model_dir = model_dir or default_model_dir()
    candidates: list[Path] = []
    if artifact is not None and artifact.exists():
        candidates.append(artifact)
    if model_dir.exists():
        candidates.extend(sorted(model_dir.glob(f"model_{horizon.lower()}_{model_type}*.joblib")))
    best: tuple[date, dict, Path] | None = None
    unsafe: list[str] = []
    other_source: list[str] = []
    source = get_settings().data.source
    for path in dict.fromkeys(candidates):
        bundle = _load(path)
        if not bundle or str(bundle.get("horizon", horizon)).upper() != horizon.upper():
            continue
        trained_on = bundle.get("data_source")
        if trained_on and trained_on != source:
            # A model trained on real data must not score synthetic features, and vice versa.
            other_source.append(f"{path.name} (trained on {trained_on})")
            continue
        through = labels_through(bundle)
        if not is_safe_for(bundle, as_of):
            unsafe.append(f"{path.name} (labels through {through})")
            continue
        if best is None or through > best[0]:
            best = (through, bundle, path)
    if best:
        return best[1], str(best[2]), "ok"
    if unsafe:
        return None, None, (
            "every checkpoint was trained on outcomes after this date, so using it would be look-ahead: "
            + ", ".join(unsafe[:5])
        )
    if other_source:
        return None, None, f"no checkpoint trained on data source '{source}': " + ", ".join(other_source[:5])
    if artifact is not None and not artifact.exists():
        return None, None, f"artifact not found: {artifact}"
    return None, None, "no trained checkpoint in data/models"


def _skill_note(bundle: dict) -> str:
    """State the checkpoint's out-of-sample quality next to every prediction."""
    aggregate = (bundle.get("metrics") or {}).get("aggregate") or {}
    auc, brier = aggregate.get("auc"), aggregate.get("brier")
    if auc is None or brier is None:
        return "Walk-forward skill unknown."
    verdict = "no ranking skill (AUC near 0.5)" if abs(auc - 0.5) < 0.05 else "some ranking signal"
    return f"Walk-forward AUC {auc:.2f}, Brier {brier:.3f} on {aggregate.get('n')} test rows: {verdict}."


def _placeholder(ticker: str, as_of: date, horizon: str, features: dict, note: str) -> MLPrediction:
    return MLPrediction(
        ticker=ticker.upper(),
        as_of=as_of,
        horizon=horizon,
        positive_return_probability=0.5,
        model="placeholder (untrained)",
        features=features,
        trained_through=None,
        is_placeholder=True,
        notes=note,
    )


def predict(
    ticker: str,
    as_of: date,
    horizon: str | None = None,
    model_type: str | None = None,
) -> MLPrediction:
    settings = get_settings()
    horizon = horizon or settings.ml.horizon
    model_type = model_type or settings.ml.model_type
    features = features_for(ticker, as_of)

    artifact = _artifact_path(settings.ml.artifact_path)
    bundle, bundle_path, load_error = select_bundle(as_of, horizon, model_type, artifact)
    if bundle is None and settings.ml.auto_train:
        try:
            bundle = ensure_model(horizon, model_type, as_of=as_of)
            load_error = "ok"
        except Exception as exc:
            load_error = f"automatic training failed: {exc}"

    if bundle is None:
        note = f"{settings.ml.notes} ({load_error})"
        note += " Train with scripts/train_ml.py (use --yearly for historical analysis dates)."
        return _placeholder(ticker, as_of, horizon, features, note)

    try:
        feature_names = bundle.get("feature_names") or list(features)
        row = pd.DataFrame([features])[feature_names]
        probability = float(bundle["model"].predict_proba(row)[0, 1])
        prediction = MLPrediction(
            ticker=ticker.upper(),
            as_of=as_of,
            horizon=horizon,
            positive_return_probability=round(probability, 4),
            model=f"{bundle.get('model_type', model_type)} ({horizon})",
            features={k: (None if v is None else float(v)) for k, v in features.items()},
            trained_through=date.fromisoformat(bundle["trained_through"]) if bundle.get("trained_through") else None,
            is_placeholder=False,
            notes=(
                f"Checkpoint {Path(bundle_path).name if bundle_path else 'auto-trained'}; training labels end "
                f"{labels_through(bundle)}, on or before the analysis date. Probability of a positive "
                f"return over {horizon}. Evaluated independently of the LLM agents. "
                + _skill_note(bundle)
            ),
        )
        ResearchRepository().save_ml_prediction(prediction)
        return prediction
    except Exception as exc:  # keep research runs resilient
        return _placeholder(
            ticker,
            as_of,
            horizon,
            features,
            f"{settings.ml.notes} Prediction failed: {exc}",
        )
