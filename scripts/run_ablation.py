#!/usr/bin/env python
"""Run the ablation study and print a results table."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.ablation import ablation_table, run_ablation  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare system architectures on historical tasks.")
    parser.add_argument("--limit", type=int, default=3, help="Cases per variant.")
    parser.add_argument("--variants", nargs="*", default=None)
    parser.add_argument("--tickers", nargs="*", default=None)
    parser.add_argument("--dates", nargs="*", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    result = run_ablation(
        variants=args.variants,
        limit=args.limit,
        tickers=args.tickers,
        dates=args.dates,
    )
    print(f"\nAblation over {result['n_tasks']} tasks:\n")
    print(ablation_table(result["rows"]))
    print("\nCalibration:")
    for variant, calibration in result["calibration"].items():
        print(
            f"  {variant:<24} ECE={calibration.get('ece')}  Brier={calibration.get('brier')}  n={calibration.get('n')}"
        )
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
