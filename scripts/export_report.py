#!/usr/bin/env python
"""Run the pipeline and export a standalone Markdown research report."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.workflow import ResearchEngine  # noqa: E402


def render(report) -> str:
    lines = [
        f"# {report.company_name} ({report.ticker}) — Equity Research",
        "",
        f"**Analysis date:** {report.as_of}  ",
        f"**Rating:** {report.rating}  ",
        f"**Confidence:** {report.confidence*100:.0f}%  ",
        f"**Judge score:** {report.judges.overall:.1f}/100  ",
        f"**Data source:** {report.metadata.get('data_source', 'n/a')}  ",
        f"**Variant:** {report.metadata.get('variant_label', report.metadata.get('variant', 'n/a'))}",
        "",
        "---",
        "",
    ]
    for section in report.sections:
        if section.key == "evaluation":
            continue
        lines.extend([f"## {section.title}", "", section.body, ""])
    lines.extend(["## Evaluation Scores", ""])
    for score in report.judges.scores:
        lines.append(f"- **{score.judge.title()}:** {score.score:.1f}/100 — {score.rationale}")
    lines.append("")
    if report.evaluation:
        lines.extend(["## Forward Returns", ""])
        if report.evaluation.backtests:
            lines.extend(
                [
                    "| Horizon | Return | Benchmark | Excess | Max DD | Volatility | Sharpe | Direction |",
                    "|---:|---:|---:|---:|---:|---:|---:|---|",
                ]
            )
            for item in report.evaluation.backtests:
                def pct(value):
                    return "n/a" if value is None else f"{value*100:+.1f}%"

                direction = (
                    "n/a"
                    if item.directional_correct is None
                    else ("correct" if item.directional_correct else "incorrect")
                )
                lines.append(
                    f"| {item.horizon_months}M | {pct(item.forward_return)} | {pct(item.benchmark_return)} | "
                    f"{pct(item.excess_return)} | {pct(item.max_drawdown)} | {pct(item.annualized_volatility)} | "
                    f"{item.sharpe if item.sharpe is not None else 'n/a'} | {direction} |"
                )
        if report.evaluation.ml:
            ml = report.evaluation.ml
            lines.extend(["", "## ML Prediction", ""])
            if ml.is_placeholder or "placeholder" in ml.model:
                lines.extend(
                    [
                        "**Placeholder — no model trained.** The probability is an uninformative 0.5 prior.",
                        "",
                        ml.notes,
                    ]
                )
            else:
                lines.append(
                    f"Probability of a positive {ml.horizon} return: "
                    f"**{ml.positive_return_probability*100:.1f}%** (`{ml.model}`)."
                )
    lines.extend(
        [
            "",
            "## Run Metadata",
            "",
            f"- Agents executed: {report.cost.agents_executed}",
            f"- LLM calls: {report.cost.llm_calls}",
            f"- Tool calls: {report.cost.tool_calls}",
            f"- Retrieval calls: {report.cost.retrieval_calls}",
            f"- Sources: {report.cost.sources_retrieved}",
            f"- Latency: {report.cost.latency_ms/1000:.1f}s",
            f"- Estimated cost: ${report.cost.estimated_cost_usd:.4f}",
            "",
            f"> {report.disclaimer}",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a research report as Markdown.")
    parser.add_argument("ticker")
    parser.add_argument("--as-of", default=None)
    parser.add_argument("--variant", default="full")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    report = ResearchEngine().run(args.ticker, args.as_of, variant=args.variant, persist=False)
    out = Path(args.out or f"reports/{report.ticker}_{report.as_of}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(report), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
