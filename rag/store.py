"""SQLite + FTS5 vector store with point-in-time filtering."""

from __future__ import annotations

import re
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from core.utils import dumps, iso_now, parse_date, stable_id
from database.db import session
from rag.embeddings import blob_to_embedding, embedding_to_blob, get_embedder

MAX_CHARS = 900
OVERLAP = 120


def _chunk_text(text: str, max_chars: int = MAX_CHARS, overlap: int = OVERLAP) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text.strip())
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            start = 0
            while start < len(paragraph):
                end = min(start + max_chars, len(paragraph))
                if end < len(paragraph):
                    split = paragraph.rfind(". ", start, end)
                    if split > start + max_chars // 2:
                        end = split + 1
                chunks.append(paragraph[start:end].strip())
                start = max(end - overlap, start + 1)
        elif len(current) + len(paragraph) + 2 <= max_chars:
            current = f"{current}\n\n{paragraph}".strip()
        else:
            if current:
                chunks.append(current)
            current = paragraph
    if current:
        chunks.append(current)
    return [c for c in chunks if len(c) > 40]


class VectorStore:
    def __init__(self, path: Path | None = None):
        self.path = path

    # ---------------------------------------------------------------- write
    def add_document(self, document: dict[str, Any], replace: bool = True) -> int:
        ticker = document["ticker"].upper()
        doc_id = document.get("id") or stable_id(ticker, document["title"], document["published_at"], prefix="doc_")
        published = parse_date(document.get("published_at")) or date.today()
        sections = document.get("sections") or [("Document", document.get("text", ""))]
        embedder = get_embedder()
        rows: list[tuple[Any, ...]] = []
        chunk_index = 0
        page_cursor = 1
        for section_name, section_text in sections:
            for chunk in _chunk_text(section_text):
                chunk_id = stable_id(doc_id, chunk_index, chunk[:60], prefix="chunk_")
                page = 1 + (page_cursor - 1) // 2400
                page_cursor += len(chunk) + 2
                embedding = embedder.embed(f"{document['title']}. {section_name}. {chunk}")
                rows.append(
                    (
                        chunk_id,
                        doc_id,
                        ticker,
                        chunk_index,
                        page,
                        section_name,
                        chunk,
                        embedding_to_blob(embedding),
                        embedder.dim,
                        published.isoformat(),
                        document.get("doc_type", "document"),
                        float(document.get("source_quality", 0.5)),
                    )
                )
                chunk_index += 1
        if not rows:
            return 0
        with session(self.path) as conn:
            if replace:
                existing = conn.execute(
                    "SELECT id FROM chunks WHERE document_id = ?", (doc_id,)
                ).fetchall()
                if existing:
                    conn.execute(
                        "DELETE FROM chunks_fts WHERE chunk_id IN (SELECT id FROM chunks WHERE document_id = ?)",
                        (doc_id,),
                    )
                    conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
                conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            conn.execute(
                """
                INSERT OR REPLACE INTO documents
                (id, ticker, doc_type, title, source, url, published_at, source_quality, metadata_json, text)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    ticker,
                    document.get("doc_type", "document"),
                    document.get("title", ""),
                    document.get("source", ""),
                    document.get("url"),
                    published.isoformat(),
                    float(document.get("source_quality", 0.5)),
                    dumps(document.get("metadata", {})),
                    document.get("text", ""),
                ),
            )
            conn.executemany(
                """
                INSERT OR REPLACE INTO chunks
                (id, document_id, ticker, chunk_index, page, section, text, embedding,
                 embedding_dim, published_at, doc_type, source_quality)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.executemany(
                "INSERT INTO chunks_fts (chunk_id, text) VALUES (?, ?)",
                [(row[0], row[6]) for row in rows],
            )
        return len(rows)

    def has_document(self, document_id: str) -> bool:
        with session(self.path) as conn:
            return conn.execute(
                "SELECT 1 FROM documents WHERE id = ? LIMIT 1", (document_id,)
            ).fetchone() is not None

    def get_meta(self, key: str) -> str | None:
        with session(self.path) as conn:
            row = conn.execute("SELECT value FROM store_meta WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with session(self.path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO store_meta (key, value, updated_at) VALUES (?, ?, ?)",
                (key, value, iso_now()),
            )

    def delete_ticker(self, ticker: str) -> None:
        ticker = ticker.upper()
        with session(self.path) as conn:
            conn.execute(
                "DELETE FROM chunks_fts WHERE chunk_id IN (SELECT id FROM chunks WHERE ticker = ?)",
                (ticker,),
            )
            conn.execute("DELETE FROM chunks WHERE ticker = ?", (ticker,))
            conn.execute("DELETE FROM documents WHERE ticker = ?", (ticker,))

    def count(self, ticker: str | None = None) -> int:
        with session(self.path) as conn:
            if ticker:
                row = conn.execute("SELECT COUNT(*) FROM chunks WHERE ticker = ?", (ticker.upper(),)).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
            return int(row[0]) if row else 0

    # ----------------------------------------------------------------- read
    def _lexical_scores(self, conn: sqlite3.Connection, query: str, ticker: str, as_of: str) -> dict[str, float]:
        tokens = [t for t in re.findall(r"[a-zA-Z0-9]+", query.lower()) if len(t) > 2][:12]
        if not tokens:
            return {}
        fts_query = " OR ".join(tokens)
        try:
            rows = conn.execute(
                """
                SELECT f.chunk_id, bm25(chunks_fts) AS rank
                FROM chunks_fts f
                JOIN chunks c ON c.id = f.chunk_id
                WHERE chunks_fts MATCH ? AND c.ticker = ? AND c.published_at <= ?
                ORDER BY rank LIMIT 80
                """,
                (fts_query, ticker, as_of),
            ).fetchall()
            if rows:
                ranks = [abs(float(r["rank"])) for r in rows]
                max_rank = max(ranks) or 1.0
                return {r["chunk_id"]: abs(float(r["rank"])) / max_rank for r in rows}
        except sqlite3.OperationalError:
            pass
        return {}

    def search(
        self,
        query: str,
        ticker: str,
        as_of: date,
        k: int = 8,
        doc_types: list[str] | None = None,
        vector_weight: float = 0.55,
    ) -> list[dict[str, Any]]:
        ticker = ticker.upper()
        as_of_iso = as_of.isoformat()
        with session(self.path) as conn:
            sql = (
                "SELECT c.id AS id, c.document_id AS document_id, c.ticker AS ticker, "
                "c.page AS page, c.section AS section, c.text AS text, c.embedding AS embedding, "
                "c.embedding_dim AS embedding_dim, c.published_at AS published_at, "
                "c.doc_type AS doc_type, c.source_quality AS source_quality, "
                "d.title AS title, d.source AS source, d.url AS url "
                "FROM chunks c JOIN documents d ON d.id = c.document_id "
                "WHERE c.ticker = ? AND c.published_at <= ?"
            )
            params: list[Any] = [ticker, as_of_iso]
            if doc_types:
                placeholders = ",".join("?" for _ in doc_types)
                sql += f" AND c.doc_type IN ({placeholders})"
                params.extend(doc_types)
            rows = conn.execute(sql, params).fetchall()
            if not rows:
                return []
            lexical = self._lexical_scores(conn, query, ticker, as_of_iso)
            query_vec = get_embedder().embed(query)
            scored: list[dict[str, Any]] = []
            for row in rows:
                vector = blob_to_embedding(row["embedding"], int(row["embedding_dim"] or 512))
                cosine = float(np.dot(query_vec, vector))
                lex = lexical.get(row["id"], 0.0)
                quality = float(row["source_quality"] or 0.5)
                score = vector_weight * max(cosine, 0.0) + (1 - vector_weight) * lex + 0.06 * quality
                if score <= 0.01:
                    continue
                scored.append(
                    {
                        "chunk_id": row["id"],
                        "document_id": row["document_id"],
                        "ticker": row["ticker"],
                        "page": row["page"],
                        "section": row["section"],
                        "text": row["text"],
                        "published_at": row["published_at"],
                        "doc_type": row["doc_type"],
                        "source_quality": quality,
                        "title": row["title"],
                        "source": row["source"],
                        "url": row["url"],
                        "vector_score": round(cosine, 4),
                        "lexical_score": round(lex, 4),
                        "score": round(score, 4),
                    }
                )
            scored.sort(key=lambda x: x["score"], reverse=True)
            return scored[:k]

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        with session(self.path) as conn:
            row = conn.execute(
                """
                SELECT c.*, d.title, d.source, d.url
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE c.id = ?
                """,
                (chunk_id,),
            ).fetchone()
            if not row:
                return None
            return {
                "chunk_id": row["id"],
                "document_id": row["document_id"],
                "ticker": row["ticker"],
                "page": row["page"],
                "section": row["section"],
                "text": row["text"],
                "published_at": row["published_at"],
                "doc_type": row["doc_type"],
                "source_quality": row["source_quality"],
                "title": row["title"],
                "source": row["source"],
                "url": row["url"],
            }

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with session(self.path) as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
            return dict(row) if row else None

    def documents(self, ticker: str, as_of: date | None = None) -> list[dict[str, Any]]:
        with session(self.path) as conn:
            sql = "SELECT id, ticker, doc_type, title, source, url, published_at, source_quality FROM documents WHERE ticker = ?"
            params: list[Any] = [ticker.upper()]
            if as_of:
                sql += " AND published_at <= ?"
                params.append(as_of.isoformat())
            rows = conn.execute(sql + " ORDER BY published_at DESC", params).fetchall()
            return [dict(r) for r in rows]
