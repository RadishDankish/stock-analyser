#!/usr/bin/env python
"""Train and evaluate the walk-forward ML model.

Examples:
    # Real data (download bundles first with scripts/download_data.py), latest model:
    python scripts/train_ml.py --source local

    # Plus one checkpoint per year, so historical analysis dates get a model whose
    # training labels end before that date (no look-ahead):
    python scripts/train_ml.py --source local --yearly 2021

Checkpoints are written to data/models/ (or EQUITY_ML_MODEL_DIR). ml/predict.py picks
the newest checkpoint that is safe for each analysis date automatically.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _print_result(result: dict) -> None:
    print(json.dumps({k: v for k, v in result.items() if k != "folds"}, indent=2, default=str))
    print("Walk-forward folds:")
    for fold in result["folds"]:
        print(
            f"  test {fold.get('test_year')}: train={fold.get('train_rows')} test={fold.get('test_rows')} "
            f"auc={fold.get('auc')} accuracy={fold.get('accuracy')} brier={fold.get('brier')}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--horizon", default="3M", choices=["3M", "6M", "12M"])
    parser.add_argument("--model", default="logistic", choices=["logistic", "hgb"])
    parser.add_argument("--tickers", nargs="*", default=None)
    parser.add_argument(
        "--source",
        choices=["local", "synthetic", "live", "auto"],
        default=None,
        help="Data source to train on (sets EQUITY_DATA_SOURCE). Default: current setting.",
    )
    parser.add_argument(
        "--yearly",
        type=int,
        metavar="FIRST_YEAR",
        default=None,
        help="Also train one checkpoint per year from FIRST_YEAR to this year, each using only "
        "labels that end by 1 January of that year.",
    )
    args = parser.parse_args()

    if args.source:
        os.environ["EQUITY_DATA_SOURCE"] = args.source
    from core.config import get_settings
    from ml.train import train_model

    source = get_settings().data.source
    print(f"Data source: {source}")
    if source == "synthetic":
        print("WARNING: training on synthetic fixtures; the model says nothing about real markets.")

    if args.yearly:
        for year in range(args.yearly, date.today().year + 1):
            cutoff = date(year, 1, 1)
            print(f"\n=== Checkpoint for analysis dates from {cutoff} ===")
            try:
                _print_result(train_model(args.horizon, args.model, args.tickers, as_of=cutoff))
            except ValueError as exc:
                print(f"  skipped: {exc}")

    print("\n=== Latest checkpoint ===")
    _print_result(train_model(horizon=args.horizon, model_type=args.model, tickers=args.tickers))


if __name__ == "__main__":
    main()
