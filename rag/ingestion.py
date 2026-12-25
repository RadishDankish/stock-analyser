"""Document ingestion pipeline."""

from __future__ import annotations

from datetime import date
from typing import Any

from core.config import get_settings
from core.utils import stable_id
from data import providers
from rag.store import VectorStore


def _news_document(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": f"news:{item['ticker']}:{stable_id(item['title'], item['date'])}",
        "ticker": item["ticker"],
        "doc_type": "news",
        "title": item["title"],
        "source": item["source"],
        "url": item.get("url"),
        "published_at": item["date"],
        "source_quality": 0.5,
        "sections": [("Article", item["text"])],
        "text": item["text"],
        "metadata": {"category": item.get("category", "news"), "sentiment": item.get("sentiment", 0)},
    }


def ingest_ticker(
    ticker: str,
    as_of: date,
    store: VectorStore | None = None,
    include_news: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Ingest filings, transcripts and news available at ``as_of``."""
    store = store or VectorStore()
    ticker = ticker.upper()
    mode = get_settings().data.source
    meta_key = f"{ticker}:source_mode"
    previous_mode = store.get_meta(meta_key)
    if force or previous_mode != mode:
        store.delete_ticker(ticker)
    stats: dict[str, Any] = {"ticker": ticker, "as_of": as_of.isoformat(), "mode": mode, "documents": 0, "chunks": 0, "by_type": {}}
    documents = providers.get_documents(ticker, as_of)
    if include_news:
        documents.extend(_news_document(item) for item in providers.get_news_items(ticker, as_of))
    for document in documents:
        doc_id = document["id"]
        if not force and store.has_document(doc_id):
            continue
        chunks = store.add_document(document)
        if chunks:
            stats["documents"] += 1
            stats["chunks"] += chunks
            doc_type = document.get("doc_type", "document")
            stats["by_type"][doc_type] = stats["by_type"].get(doc_type, 0) + 1
    stats["total_chunks"] = store.count(ticker)
    store.set_meta(meta_key, mode)
    return stats


def ingest_all(tickers: list[str], as_of: date, include_news: bool = True) -> list[dict[str, Any]]:
    store = VectorStore()
    return [ingest_ticker(ticker, as_of, store=store, include_news=include_news) for ticker in tickers]
