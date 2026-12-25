#!/usr/bin/env python
"""Build the StockAgentBench historical task set."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.benchmark import build_tasks  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Build historical benchmark tasks.")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--tickers", nargs="*", default=None)
    parser.add_argument("--dates", nargs="*", default=None)
    args = parser.parse_args()
    tasks = build_tasks(tickers=args.tickers, dates=args.dates, max_cases=args.limit)
    print(f"Built {len(tasks)} tasks.\n")
    print("| # | Ticker | As of | 3M | 6M | 12M |")
    print("|---:|---|---|---:|---:|---:|")
    for task in tasks:
        horizons = {item["horizon_months"]: item.get("forward_return") for item in task.ground_truth.get("horizons", [])}
        def pct(value):
            return "n/a" if value is None else f"{value*100:+.1f}%"
        print(
            f"| {task.case_number} | {task.ticker} | {task.as_of} | "
            f"{pct(horizons.get(3))} | {pct(horizons.get(6))} | {pct(horizons.get(12))} |"
        )


if __name__ == "__main__":
    main()
