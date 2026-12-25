#!/usr/bin/env python
"""Download FNSPID historical news once into data/external/fnspid/ (one gzip CSV per ticker).

FNSPID: Dong, Fan & Peng (2024), arXiv:2402.06698. Licence CC BY-NC 4.0 (non-commercial).
Streams ~5.7 GB (All_external.csv); only five columns are stored. Re-run the same command
to resume an interrupted download.

Examples:
    python scripts/fetch_fnspid.py                 # all tickers
    python scripts/fetch_fnspid.py --tickers NVDA AAPL MSFT
    python scripts/fetch_fnspid.py --restart       # ignore the checkpoint, start over

Then copy one ticker into its bundle:
    python scripts/download_data.py NVDA --sources news_fnspid
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.fnspid import FNSPID_LICENSE, download_fnspid, fnspid_dir  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tickers", nargs="*", help="Keep only these tickers (default: all)")
    parser.add_argument("--restart", action="store_true", help="Ignore any checkpoint and start over")
    args = parser.parse_args()

    print(f"FNSPID -> {fnspid_dir()}  (licence: {FNSPID_LICENSE})", flush=True)
    meta = download_fnspid(
        tickers=args.tickers or None,
        resume=not args.restart,
        log=lambda message: print(message, flush=True),
    )
    summary = {k: v for k, v in meta.items() if k != "counts"}
    print("DONE " + json.dumps(summary), flush=True)
    top = sorted(meta["counts"].items(), key=lambda kv: kv[1], reverse=True)[:10]
    print("Top tickers by rows: " + ", ".join(f"{t}={n}" for t, n in top), flush=True)


if __name__ == "__main__":
    main()
