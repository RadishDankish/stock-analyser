"""Retrieval helpers used by agents and the evidence pipeline."""

from __future__ import annotations

from datetime import date
from typing import Any

from core.schemas import Citation
from core.utils import parse_date
from rag.ingestion import ingest_ticker
from rag.store import VectorStore


def ensure_ingested(ticker: str, as_of: date, store: VectorStore | None = None) -> dict[str, Any]:
    store = store or VectorStore()
    # Always run the incremental ingestion: docs are skipped by stable id, and
    # this ensures a later analysis date can see documents that were not yet
    # published when an earlier run populated the store.
    return ingest_ticker(ticker, as_of, store=store)


def retrieve(
    query: str,
    ticker: str,
    as_of: date,
    k: int = 8,
    doc_types: list[str] | None = None,
    store: VectorStore | None = None,
    auto_ingest: bool = True,
) -> list[dict[str, Any]]:
    store = store or VectorStore()
    if auto_ingest and store.count(ticker) == 0:
        ingest_ticker(ticker, as_of, store=store)
    return store.search(query, ticker, as_of, k=k, doc_types=doc_types)


def build_context(chunks: list[dict[str, Any]], max_chars: int = 6000) -> str:
    parts: list[str] = []
    used = 0
    for index, chunk in enumerate(chunks, start=1):
        label = f"[{index}] {chunk.get('doc_type','doc')} {chunk.get('published_at','')} p.{chunk.get('page','?')}"
        text = f"{label}\n{chunk['text']}"
        if used + len(text) > max_chars:
            break
        parts.append(text)
        used += len(text)
    return "\n\n".join(parts)


def citation_from_chunk(chunk: dict[str, Any], claim_text: str = "", quote_chars: int = 360) -> Citation:
    text = chunk.get("text", "")
    return Citation(
        chunk_id=chunk.get("chunk_id", ""),
        document_id=chunk.get("document_id", ""),
        source=chunk.get("source", ""),
        title=chunk.get("title", ""),
        doc_type=chunk.get("doc_type", "document"),
        page=chunk.get("page"),
        section=chunk.get("section"),
        url=chunk.get("url"),
        published_at=parse_date(chunk.get("published_at")),
        quote=text[:quote_chars],
        source_quality=float(chunk.get("source_quality", 0.5)),
        relevance=float(chunk.get("score", 0.0)),
    )


def retrieve_with_citations(
    query: str, ticker: str, as_of: date, k: int = 6, doc_types: list[str] | None = None
) -> list[Citation]:
    chunks = retrieve(query, ticker, as_of, k=k, doc_types=doc_types)
    return [citation_from_chunk(chunk) for chunk in chunks]
