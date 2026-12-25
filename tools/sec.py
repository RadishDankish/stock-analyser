"""SEC filing retrieval wrappers."""

from __future__ import annotations

from datetime import date
from typing import Any

from data import providers


def get_sec_filings(ticker: str, as_of: date | None = None, form_type: str | None = None) -> list[dict[str, Any]]:
    cutoff = as_of or date.today()
    docs = providers.get_documents(ticker, cutoff)
    if form_type:
        docs = [d for d in docs if d["doc_type"].upper() == form_type.upper()]
    return [
        {
            "id": d["id"],
            "ticker": d["ticker"],
            "doc_type": d["doc_type"],
            "title": d["title"],
            "source": d["source"],
            "url": d.get("url"),
            "published_at": d["published_at"].isoformat() if isinstance(d["published_at"], date) else d["published_at"],
            "source_quality": d.get("source_quality", 0.5),
        }
        for d in docs
    ]


def get_filing_text(document_id: str, ticker: str, as_of: date | None = None) -> dict[str, Any] | None:
    cutoff = as_of or date.today()
    for doc in providers.get_documents(ticker, cutoff):
        if doc["id"] == document_id:
            return {
                "id": doc["id"],
                "title": doc["title"],
                "text": doc["text"],
                "sections": doc.get("sections", []),
                "published_at": doc["published_at"].isoformat(),
                "source": doc["source"],
                "url": doc.get("url"),
            }
    return None


def search_filings(ticker: str, query: str, as_of: date | None = None, limit: int = 5) -> list[dict[str, Any]]:
    from core.utils import lexical_overlap

    cutoff = as_of or date.today()
    docs = providers.get_documents(ticker, cutoff)
    scored = sorted(docs, key=lambda d: lexical_overlap(query, d["text"]), reverse=True)
    return [
        {
            "id": d["id"],
            "doc_type": d["doc_type"],
            "title": d["title"],
            "published_at": d["published_at"].isoformat(),
            "score": round(lexical_overlap(query, d["text"]), 4),
            "excerpt": d["text"][:600],
            "source": d["source"],
            "url": d.get("url"),
        }
        for d in scored[:limit]
    ]
