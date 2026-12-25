#!/usr/bin/env python
"""Ingest point-in-time documents into the evidence store."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.ingestion import ingest_ticker  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest filings, transcripts and news.")
    parser.add_argument("tickers", nargs="+")
    parser.add_argument("--as-of", default=date.today().isoformat())
    parser.add_argument("--no-news", action="store_true")
    args = parser.parse_args()
    as_of = date.fromisoformat(args.as_of)
    for ticker in args.tickers:
        stats = ingest_ticker(ticker, as_of, include_news=not args.no_news, force=True)
        print(
            f"{ticker}: {stats['documents']} documents, {stats['chunks']} chunks "
            f"({stats['total_chunks']} total in store)"
        )


if __name__ == "__main__":
    main()
