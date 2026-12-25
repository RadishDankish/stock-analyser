"""News retrieval and event extraction."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from core.utils import tokenize
from data import providers
from tools.sentiment import score_texts

# Synthetic fixtures carry designed sentiment values; they are not re-scored.
SYNTHETIC_SOURCE = "Synthetic Newswire"
from tools.financial_data import compute_fundamental_metrics


def search_news(ticker: str, query: str | None = None, as_of: date | None = None, limit: int = 12) -> list[dict[str, Any]]:
    cutoff = as_of or date.today()
    items = providers.get_news_items(ticker, cutoff)
    if query:
        query_tokens = set(tokenize(query))
        scored = []
        for item in items:
            text_tokens = set(tokenize(f"{item['title']} {item['text']}"))
            overlap = len(query_tokens & text_tokens) / max(len(query_tokens), 1)
            scored.append((overlap, item))
        items = [item for score, item in sorted(scored, key=lambda x: x[0], reverse=True) if score > 0]
    return items[:limit]


def news_lookback_days() -> int:
    from core.config import get_settings

    return int(get_settings().research.get("news_lookback_days", 180))


def extract_events(
    ticker: str, as_of: date, limit: int = 10, lookback_days: int | None = None
) -> list[dict[str, Any]]:
    """Convert news into structured events with sentiment and impact.

    Only items published within ``lookback_days`` before ``as_of`` count as recent events
    (default ``research.news_lookback_days`` = 180), so an analysis never presents headlines
    from years earlier as recent news.
    """
    window = news_lookback_days() if lookback_days is None else lookback_days
    earliest = as_of - timedelta(days=window)
    items = [i for i in providers.get_news_items(ticker, as_of) if i["date"] >= earliest]
    items = sorted(items, key=lambda x: x["date"], reverse=True)[:limit]
    real = [i for i, item in enumerate(items) if item.get("source") != SYNTHETIC_SOURCE]
    rescored: dict[int, float] = {}
    method = "synthetic fixture"
    if real:
        scores, method = score_texts([items[i].get("title") or items[i].get("event") or "" for i in real])
        rescored = dict(zip(real, scores))
    out: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        sentiment = float(rescored.get(index, item.get("sentiment") or 0.0))
        impact = "positive" if sentiment > 0.15 else "negative" if sentiment < -0.15 else "neutral"
        out.append(
            {
                "event": item["event"],
                "date": item["date"],
                "sentiment": round(sentiment, 3),
                "potential_impact": impact,
                "summary": item["text"],
                "source": item["source"],
                "url": item.get("url"),
                "category": item.get("category", "news"),
                "doc_type": item.get("doc_type", "news"),
                "title": item.get("title", item["event"]),
                "sentiment_method": method if index in rescored else "synthetic fixture",
            }
        )
    return out


def news_sentiment_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    if not events:
        return {"mean_sentiment": 0.0, "positive": 0, "negative": 0, "neutral": 0, "trend": "neutral", "method": "none"}
    sentiments = [e["sentiment"] for e in events]
    positive = sum(1 for e in events if e["potential_impact"] == "positive")
    negative = sum(1 for e in events if e["potential_impact"] == "negative")
    neutral = len(events) - positive - negative
    mean = sum(sentiments) / len(sentiments)
    recent = sum(sentiments[: max(1, len(sentiments) // 2)]) / max(1, len(sentiments) // 2)
    trend = "improving" if recent > mean + 0.05 else "deteriorating" if recent < mean - 0.05 else "stable"
    return {
        "mean_sentiment": round(mean, 4),
        "positive": positive,
        "negative": negative,
        "neutral": neutral,
        "trend": trend,
        "method": ", ".join(sorted({e.get("sentiment_method", "unknown") for e in events})),
    }
