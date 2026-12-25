#!/usr/bin/env python
"""Run a research report from the command line."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.utils import json_safe  # noqa: E402
from agents.workflow import ResearchEngine  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the multi-agent equity research pipeline.")
    parser.add_argument("ticker", help="Ticker symbol, e.g. NVDA")
    parser.add_argument("--as-of", default=None, help="Analysis date (YYYY-MM-DD). Defaults to today.")
    parser.add_argument(
        "--variant",
        default="full",
        choices=["llm", "rag", "multi_agent", "multi_agent_verification", "full"],
    )
    parser.add_argument("--no-eval", action="store_true", help="Skip backtest/ML/temporal evaluation.")
    parser.add_argument("--no-persist", action="store_true", help="Do not write the run to SQLite.")
    parser.add_argument("--out", default=None, help="Optional path to write the JSON report.")
    args = parser.parse_args()

    report = ResearchEngine().run(
        args.ticker,
        args.as_of,
        variant=args.variant,
        persist=not args.no_persist,
        include_evaluation=not args.no_eval,
    )
    print(f"\n{report.ticker} — {report.company_name} — as of {report.as_of}")
    print(f"Rating: {report.rating}   Confidence: {report.confidence*100:.0f}%")
    print(f"Judge overall: {report.judges.overall:.1f}/100")
    for score in report.judges.scores:
        print(f"  {score.judge:<14} {score.score:6.1f}  {'pass' if score.passed else 'review'}")
    print(f"\n{report.executive_summary}\n")
    if report.evaluation:
        print("Forward returns:")
        for backtest in report.evaluation.backtests:
            value = "n/a" if backtest.forward_return is None else f"{backtest.forward_return*100:+.1f}%"
            print(f"  {backtest.horizon_months:>2}M: {value}")
        if report.evaluation.ml:
            print(f"ML P(positive 3M): {report.evaluation.ml.positive_return_probability*100:.1f}%")
    print(f"Cost: ${report.cost.estimated_cost_usd:.4f}   Latency: {report.cost.latency_ms/1000:.1f}s")
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(json_safe(report), indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
