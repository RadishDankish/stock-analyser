#!/usr/bin/env python
"""Portfolio simulation from benchmark ratings (see evaluation/portfolio.py).

    python scripts/run_portfolio.py reports/benchmark_real_2026-11-28_full.json
    python scripts/run_portfolio.py reports/benchmark_real_2026-11-28_*.json   # one Buy portfolio per variant

The first file also gives the rating-free baselines (equal-weight universe, SPY, Hold-rated).
Prices come from the data source the benchmark used (``summary.source``, usually ``local``).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="benchmark JSON files written by scripts/run_benchmark.py")
    parser.add_argument("--cost-bps", type=float, default=10.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    files = [f for pattern in args.files for f in sorted(glob.glob(pattern))]
    files = [f for f in files if not Path(f).name.startswith("ablation_")]
    if not files:
        raise SystemExit("no benchmark files matched")
    payloads = [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]
    os.environ["EQUITY_DATA_SOURCE"] = payloads[0]["summary"].get("source", "local")
    from evaluation.portfolio import compare, portfolio_markdown

    combined: dict = {"strategies": {}, "cost_bps": args.cost_bps, "files": files}
    for index, (path, payload) in enumerate(zip(files, payloads)):
        variant = payload["summary"].get("variant", Path(path).stem)
        wanted = ["buy_rated", "universe_ew", "spy", "hold_rated"] if index == 0 else ["buy_rated"]
        result = compare(payload["cases"], cost_bps=args.cost_bps, strategies=wanted + (["spy"] if "spy" not in wanted else []))
        for name, metrics in result["strategies"].items():
            if name == "buy_rated":
                combined["strategies"][f"buy_rated ({variant})"] = metrics
            elif index == 0:
                combined["strategies"][name] = metrics
        combined["rebalance_dates"] = result["rebalance_dates"]
        combined["end"] = result["end"]
    from evaluation.portfolio import period_difference

    baseline = combined["strategies"].get("universe_ew")
    combined["vs_universe_ew"] = {}
    if baseline:
        print("Buy-rated portfolio vs equal-weight universe, per rebalance period:")
        for name, metrics in combined["strategies"].items():
            if name.startswith("buy_rated"):
                diff = period_difference(metrics, baseline)
                combined["vs_universe_ew"][name] = diff
                print(
                    f"  {name}: won {diff.get('periods_won')}/{diff.get('n_periods')} periods, "
                    f"mean difference {diff.get('mean_period_difference', 0) * 100:+.2f}% per period "
                    f"(95% CI {diff['ci95'][0] * 100:+.2f}% .. {diff['ci95'][1] * 100:+.2f}%)"
                )
    print(portfolio_markdown(combined))
    out = Path(args.out or ROOT / "reports" / f"portfolio_{'real' if os.environ['EQUITY_DATA_SOURCE'] == 'local' else os.environ['EQUITY_DATA_SOURCE']}_{date.today()}.json")
    out.write_text(json.dumps(combined, indent=2, default=str), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
