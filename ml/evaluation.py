"""ML evaluation metrics."""

from __future__ import annotations

from typing import Any, Sequence

from evaluation.calibration import brier_score, calibration_report, expected_calibration_error

try:
    from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
except Exception:  # pragma: no cover
    accuracy_score = precision_score = recall_score = roc_auc_score = None


def classification_metrics(
    y_true: Sequence[int], probabilities: Sequence[float], threshold: float = 0.5
) -> dict[str, Any]:
    predictions = [1 if p >= threshold else 0 for p in probabilities]
    out: dict[str, Any] = {
        "n": len(y_true),
        "accuracy": None,
        "precision": None,
        "recall": None,
        "auc": None,
        "brier": brier_score(probabilities, y_true) if y_true else None,
        "ece": expected_calibration_error(probabilities, y_true) if y_true else None,
    }
    if not y_true:
        return out
    if accuracy_score:
        out["accuracy"] = round(float(accuracy_score(y_true, predictions)), 6)
        try:
            out["precision"] = round(float(precision_score(y_true, predictions, zero_division=0)), 6)
            out["recall"] = round(float(recall_score(y_true, predictions, zero_division=0)), 6)
        except Exception:
            pass
        if len(set(int(v) for v in y_true)) > 1:
            out["auc"] = round(float(roc_auc_score(y_true, probabilities)), 6)
    return out


def calibration_summary(y_true: Sequence[int], probabilities: Sequence[float]) -> dict[str, Any]:
    return calibration_report(probabilities, y_true)
