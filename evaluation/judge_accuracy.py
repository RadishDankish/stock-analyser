"""Measure the claim verifier and headline sentiment against labeled samples.

Labeled files live in ``evaluation/labels/`` (see the README there):

- ``claims.jsonl``             claim / cited evidence pairs, label supported | not_supported
- ``headline_sentiment.jsonl`` headlines, label positive | negative | neutral

Each row carries ``label_source``: ``human`` (reviewed by a person), ``claude-draft``
(drafted by the assistant, awaiting human review) or ``construction`` (a constructed
negative whose label is known by how it was made). Results are reported per source so
human-reviewed accuracy can be read separately.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

LABEL_DIR = Path(__file__).resolve().parent / "labels"
SENTIMENT_THRESHOLD = 0.15  # same cut-off tools/news.py uses for positive / negative impact


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _binary_metrics(gold: list[bool], pred: list[bool]) -> dict[str, Any]:
    """Metrics with 'not supported' as the positive class (the verifier's job is to catch them)."""
    tp = sum(1 for g, p in zip(gold, pred) if not g and not p)
    fn = sum(1 for g, p in zip(gold, pred) if not g and p)
    fp = sum(1 for g, p in zip(gold, pred) if g and not p)
    tn = sum(1 for g, p in zip(gold, pred) if g and p)
    n = len(gold)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else None
    tnr = tn / (tn + fp) if tn + fp else None
    balanced = (recall + tnr) / 2 if recall is not None and tnr is not None else None
    r = lambda v: None if v is None else round(v, 4)  # noqa: E731
    return {
        "n": n,
        "accuracy": r((tp + tn) / n) if n else None,
        "balanced_accuracy": r(balanced),
        "unsupported_precision": r(precision),
        "unsupported_recall": r(recall),
        "unsupported_f1": r(f1),
        "supported_kept": r(tnr),
        "confusion": {"caught": tp, "missed": fn, "false_alarm": fp, "kept": tn},
    }


def claim_predictor(
    method: str, scorer=None, threshold: float = 0.55, second_opinion: bool = False, stats: dict | None = None
) -> Callable[[dict], tuple[bool, float]]:
    """Return row -> (predicted supported, score) for 'lexical' or 'nli'.

    With ``second_opinion`` (NLI only), uncertain or numeric pairs are re-checked by the LLM
    exactly as the verifier does it (``rag.second_opinion``); ``stats`` counts the calls.
    """
    from rag.evidence import lexical_score, nli_decision

    if method == "lexical":
        def predict(row: dict) -> tuple[bool, float]:
            score = lexical_score(row["claim"], row.get("claim_value"), row["evidence"], row.get("quote", ""))
            return score >= threshold, score

        return predict
    if method == "nli":
        from core.config import get_settings

        if scorer is None:
            from rag.nli import model_scorer

            scorer = model_scorer(get_settings().verification.nli_model)
        nli_threshold = get_settings().verification.nli_threshold

        def predict(row: dict) -> tuple[bool, float]:
            decision = nli_decision(
                row["claim"], row.get("claim_value"), row["evidence"], row.get("published"), scorer, nli_threshold
            )
            supported = decision["supported"]
            if second_opinion:
                from rag.second_opinion import ask, needs_second_opinion

                if needs_second_opinion(decision["raw_entailment"], decision["has_numbers"]):
                    opinion = ask(decision["hypothesis"], decision["premise"])
                    if stats is not None:
                        stats["asked"] = stats.get("asked", 0) + 1
                    if opinion:
                        if stats is not None:
                            stats["answered"] = stats.get("answered", 0) + 1
                        supported = opinion["label"] == "supported"
            return supported, decision["score"]

        return predict
    raise ValueError(f"unknown method {method!r}")


def evaluate_claims(rows: list[dict], method: str, scorer=None, second_opinion: bool = False) -> dict[str, Any]:
    rows = [r for r in rows if r.get("label") in ("supported", "not_supported")]
    if method == "nli" and scorer is None:
        # Score everything in one batch first (fills the cache), then decide row by row.
        from core.config import get_settings
        from rag.nli import build_premise, checkable_text, model_scorer, windows

        scorer = model_scorer(get_settings().verification.nli_model)
        premises, hypotheses = [], []
        for row in rows:
            published = row.get("published")
            suffix = f"Published on {str(published)[:10]}." if published else ""
            for window in windows(build_premise(row["evidence"], published), suffix=suffix):
                premises.append(window)
                hypotheses.append(checkable_text(row["claim"]))
        scorer(premises, hypotheses)
    stats: dict[str, int] = {}
    predict = claim_predictor(method, scorer, second_opinion=second_opinion, stats=stats)
    gold, pred, groups = [], [], defaultdict(lambda: ([], []))
    errors = []
    for row in rows:
        supported, score = predict(row)
        truth = row["label"] == "supported"
        gold.append(truth)
        pred.append(supported)
        for key in (f"source:{row.get('label_source')}", f"origin:{row.get('origin')}", f"case:{row.get('case', '').split(':')[0]}"):
            groups[key][0].append(truth)
            groups[key][1].append(supported)
        if supported != truth:
            errors.append({"id": row.get("id"), "label": row["label"], "score": round(score, 4), "claim": row["claim"][:160]})
    return {
        "method": method + (" + LLM second opinion" if second_opinion else ""),
        "second_opinion_calls": stats,
        "overall": _binary_metrics(gold, pred),
        "groups": {k: _binary_metrics(*v) for k, v in sorted(groups.items())},
        "errors": errors,
    }


def _sentiment_label(score: float) -> str:
    if score > SENTIMENT_THRESHOLD:
        return "positive"
    if score < -SENTIMENT_THRESHOLD:
        return "negative"
    return "neutral"


def evaluate_sentiment(rows: list[dict], method: str) -> dict[str, Any]:
    from tools.sentiment import score_texts

    scores, label = score_texts([r["headline"] for r in rows], method=method)
    pred = [_sentiment_label(s) for s in scores]
    gold = [r["label"] for r in rows]
    classes = ["positive", "neutral", "negative"]
    f1s = {}
    for cls in classes:
        tp = sum(1 for g, p in zip(gold, pred) if g == cls and p == cls)
        fp = sum(1 for g, p in zip(gold, pred) if g != cls and p == cls)
        fn = sum(1 for g, p in zip(gold, pred) if g == cls and p != cls)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s[cls] = round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0
    confusion = Counter(f"{g}->{p}" for g, p in zip(gold, pred))
    return {
        "method": label,
        "n": len(rows),
        "accuracy": round(sum(g == p for g, p in zip(gold, pred)) / len(rows), 4) if rows else None,
        "macro_f1": round(sum(f1s.values()) / len(classes), 4),
        "f1": f1s,
        "confusion": dict(sorted(confusion.items())),
        "label_sources": dict(Counter(r.get("label_source") for r in rows)),
    }
