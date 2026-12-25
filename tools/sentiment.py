"""Headline sentiment: FinBERT when available, lexical word list otherwise.

score in [-1, 1]:
- finbert: P(positive) - P(negative) from ProsusAI/finbert (Financial PhraseBank).
- lexical: +0.2 per positive keyword, -0.2 per negative keyword, clipped to +-0.9.

``verification.sentiment_method``: "auto" (FinBERT if cached locally, else lexical),
"finbert" (error if the model is missing) or "lexical".
"""

from __future__ import annotations

from functools import lru_cache

from core import hf
from core.config import get_settings

POSITIVE = ["beat", "growth", "record", "upgrade", "surge", "strong", "profit", "expand", "launch", "partnership"]
NEGATIVE = ["miss", "cut", "downgrade", "probe", "lawsuit", "decline", "weak", "loss", "layoff", "risk"]


def lexical_sentiment(text: str) -> float:
    lower = (text or "").lower()
    score = sum(1 for word in POSITIVE if word in lower) - sum(1 for word in NEGATIVE if word in lower)
    return max(-0.9, min(0.9, score * 0.2))


def resolve_method(method: str | None = None) -> tuple[str, str | None]:
    settings = get_settings().verification
    method = method or settings.sentiment_method
    if method == "lexical":
        return "lexical", None
    available = hf.is_available(settings.sentiment_model)
    if method == "finbert" and not available:
        raise RuntimeError(
            f"sentiment_method is 'finbert' but {settings.sentiment_model} is not in the local Hugging Face "
            "cache (or torch/transformers are missing). Run: python scripts/fetch_models.py"
        )
    return ("finbert", settings.sentiment_model) if available else ("lexical", None)


@lru_cache(maxsize=4096)
def _finbert_one(repo: str, text: str) -> float:
    probs = hf.classify(repo, [text], max_length=128)[0]
    return round(probs.get("positive", 0.0) - probs.get("negative", 0.0), 4)


def score_texts(texts: list[str], method: str | None = None) -> tuple[list[float], str]:
    """Return (scores, method label)."""
    resolved, repo = resolve_method(method)
    if resolved == "lexical":
        return [lexical_sentiment(t) for t in texts], "lexical"
    return [_finbert_one(repo, (t or "").strip()[:512]) for t in texts], f"finbert ({repo})"


def current_method_label() -> str:
    resolved, repo = resolve_method()
    return f"finbert ({repo})" if resolved == "finbert" else "lexical"
