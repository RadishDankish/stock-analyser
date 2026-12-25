#!/usr/bin/env python
"""Download a real-data bundle for one or more tickers.

Examples:
    python scripts/download_data.py NVDA --years 5
    python scripts/download_data.py AAPL MSFT --start 2020-01-01 --sources prices,fundamentals,news
    python scripts/download_data.py NVDA --sources all --price-source yahoo
    python scripts/download_data.py NVDA --sources news_fnspid   # after scripts/fetch_fnspid.py

Then analyze the downloaded bundle with:
    $env:EQUITY_DATA_SOURCE="local"
    python scripts/run_research.py NVDA --as-of 2024-06-30
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.downloader import DEFAULT_SOURCES, download_all, download_macro  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Download free real data for offline analysis.")
    parser.add_argument("tickers", nargs="+", help="Ticker symbols, e.g. NVDA AAPL")
    parser.add_argument("--start", default=None, help="YYYY-MM-DD (default: 5 years ago)")
    parser.add_argument("--end", default=None, help="YYYY-MM-DD (default: today)")
    parser.add_argument("--years", type=int, default=5)
    parser.add_argument(
        "--sources",
        default="all",
        help="Comma-separated: prices,profile,fundamentals,news,news_fnspid,filings,macro or all",
    )
    parser.add_argument("--price-source", default="auto", choices=["auto", "yahoo", "stooq", "yfinance"])
    parser.add_argument("--news-limit", type=int, default=40)
    parser.add_argument("--filing-limit", type=int, default=6)
    parser.add_argument("--no-text", action="store_true", help="Do not download full filing text")
    args = parser.parse_args()

    end = date.fromisoformat(args.end) if args.end else date.today()
    start = date.fromisoformat(args.start) if args.start else end - timedelta(days=365 * args.years)

    if args.sources == "all":
        sources = list(DEFAULT_SOURCES)
    else:
        sources = [source.strip() for source in args.sources.split(",") if source.strip()]

    print(f"Downloading {', '.join(args.tickers)} from {start} to {end}")
    print(f"Sources: {', '.join(sources)}\n")

    if "macro" in sources:
        macro = download_macro()
        print(f"macro: {macro['status']} ({len(macro.get('series', []))} series)")
        sources = [source for source in sources if source != "macro"]

    for ticker in args.tickers:
        manifest = download_all(
            ticker,
            start,
            end,
            sources=sources,
            price_source=args.price_source,
            news_limit=args.news_limit,
            filing_limit=args.filing_limit,
            download_text=not args.no_text,
        )
        print(f"\n{ticker.upper()}")
        for source, result in manifest["sources"].items():
            status = result.get("status", "?")
            detail = (
                result.get("rows")
                or result.get("periods")
                or result.get("items")
                or result.get("documents")
                or ""
            )
            print(f"  {source:<14} {status:<6} {detail}")
            if result.get("error"):
                print(f"    {result['error'][:180]}")
        print(f"  files: {len(manifest['files'])} in data/downloads/{ticker.upper()}/")
        print("  manifest:", json.dumps({"generated_at": manifest["generated_at"]}, default=str))


if __name__ == "__main__":
    main()
