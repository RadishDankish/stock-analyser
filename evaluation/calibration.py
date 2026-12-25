"""Confidence calibration: ECE, Brier score and reliability tables."""

from __future__ import annotations

from typing import Any, Sequence


def reliability_table(
    confidences: Sequence[float], outcomes: Sequence[bool | int], bins: int = 10
) -> list[dict[str, Any]]:
    if len(confidences) != len(outcomes) or not confidences:
        return []
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(bins)]
    for confidence, outcome in zip(confidences, outcomes):
        index = min(int(max(0.0, min(1.0, float(confidence))) * bins), bins - 1)
        buckets[index].append((float(confidence), int(bool(outcome))))
    table = []
    for index, bucket in enumerate(buckets):
        if not bucket:
            table.append(
                {
                    "bin": f"{index/bins:.1f}-{(index+1)/bins:.1f}",
                    "count": 0,
                    "avg_confidence": None,
                    "accuracy": None,
                    "gap": None,
                }
            )
            continue
        avg_conf = sum(c for c, _ in bucket) / len(bucket)
        accuracy = sum(o for _, o in bucket) / len(bucket)
        table.append(
            {
                "bin": f"{index/bins:.1f}-{(index+1)/bins:.1f}",
                "count": len(bucket),
                "avg_confidence": round(avg_conf, 4),
                "accuracy": round(accuracy, 4),
                "gap": round(abs(avg_conf - accuracy), 4),
            }
        )
    return table


def expected_calibration_error(
    confidences: Sequence[float], outcomes: Sequence[bool | int], bins: int = 10
) -> float | None:
    if not confidences:
        return None
    table = reliability_table(confidences, outcomes, bins)
    total = len(confidences)
    return round(
        sum((row["count"] / total) * row["gap"] for row in table if row["count"]), 6
    )


def brier_score(confidences: Sequence[float], outcomes: Sequence[bool | int]) -> float | None:
    if not confidences:
        return None
    return round(
        sum((float(c) - float(bool(o))) ** 2 for c, o in zip(confidences, outcomes)) / len(confidences),
        6,
    )


def calibration_report(
    confidences: Sequence[float],
    outcomes: Sequence[bool | int],
    bins: int = 10,
) -> dict[str, Any]:
    return {
        "n": len(confidences),
        "ece": expected_calibration_error(confidences, outcomes, bins),
        "brier": brier_score(confidences, outcomes),
        "bins": bins,
        "reliability": reliability_table(confidences, outcomes, bins),
        "mean_confidence": round(sum(confidences) / len(confidences), 4) if confidences else None,
        "base_rate": round(sum(1 for o in outcomes if o) / len(outcomes), 4) if outcomes else None,
    }


def calibration_from_cases(cases: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Cases need ``confidence`` and ``correct`` keys."""
    usable = [c for c in cases if c.get("correct") is not None and c.get("confidence") is not None]
    if not usable:
        return {"n": 0, "status": "insufficient_data", "ece": None, "brier": None, "reliability": []}
    return calibration_report(
        [float(c["confidence"]) for c in usable],
        [bool(c["correct"]) for c in usable],
    )
