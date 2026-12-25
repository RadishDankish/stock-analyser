#!/usr/bin/env python
"""Run the research benchmark over many (ticker, date) cases and analyse the results.

Default: real data (local bundles), the 10-ticker universe x 12 half-year dates
2019-06-28 ... 2024-12-31 = 120 cases, full system, verifier/sentiment as configured.

    python scripts/download_data.py SPY --start 2016-01-01 --sources prices
    python scripts/download_data.py AAPL MSFT NVDA AMZN GOOGL META AMD AVGO TSLA WMT \
        --start 2016-01-01 --sources prices,profile,fundamentals
    python scripts/run_benchmark.py                       # writes reports/benchmark_real_<date>.*

Outputs (``--out-prefix``): ``.json`` (summary + per-case rows) and ``.csv`` (per-case rows).
Confidence intervals resample whole dates (cluster bootstrap), because the 10 stocks on
one date move together and are not independent cases.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AMD", "AVGO", "TSLA", "WMT"]
DATES = [f"{y}-{md}" for y in range(2019, 2025) for md in ("06-28", "12-31")]


def case_row(report, elapsed: float) -> dict:
    verification = report.metadata.get("verification", {}) or {}
    judges = {s.judge: s.score for s in report.judges.scores} if report.judges else {}
    backtests = {b.horizon_months: b for b in (report.evaluation.backtests if report.evaluation else [])}
    ml = report.evaluation.ml if report.evaluation else None
    row = {
        "ticker": report.ticker,
        "as_of": report.as_of.isoformat(),
        "rating": report.rating,
        "confidence": round(report.confidence, 4),
        "judge_overall": report.judges.overall if report.judges else None,
        **{f"judge_{k}": v for k, v in judges.items()},
        "verification_method": verification.get("verification_method"),
        "claims": verification.get("claims"),
        "claim_support_rate": verification.get("claim_support_rate"),
        "contradicted_claims": verification.get("contradicted_claims"),
        "news_events": len(report.events),
        "ml_probability": None if ml is None or ml.is_placeholder else ml.positive_return_probability,
        "ml_model": None if ml is None else ml.model,
        "seconds": round(elapsed, 2),
    }
    for horizon in (3, 6, 12):
        b = backtests.get(horizon)
        row[f"ret_{horizon}m"] = None if b is None else b.forward_return
        row[f"excess_{horizon}m"] = None if b is None else b.excess_return
    return row


def run_cases(engine, cases, variant: str) -> tuple[list[dict], list[dict]]:
    rows, errors = [], []
    for index, (ticker, as_of) in enumerate(cases, 1):
        t0 = time.time()
        try:
            report = engine.run(ticker, as_of, variant=variant, persist=False, include_evaluation=True)
            rows.append(case_row(report, time.time() - t0))
            status = f"{rows[-1]['rating']:<4} conf={rows[-1]['confidence']:.2f} judges={rows[-1]['judge_overall']}"
        except Exception as exc:  # recorded, never hidden
            errors.append({"ticker": ticker, "as_of": as_of, "error": str(exc)[:300]})
            status = f"ERROR {str(exc)[:80]}"
        print(f"[{variant} {index:3}/{len(cases)}] {ticker:<5} {as_of}  {time.time() - t0:5.1f}s  {status}", flush=True)
    return rows, errors


def write_outputs(prefix: Path, summary: dict, rows: list[dict]) -> None:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix(".json").write_text(
        json.dumps({"summary": summary, "cases": rows}, indent=2, default=str), encoding="utf-8"
    )
    if rows:
        fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 999)
        with prefix.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="local", choices=["local", "synthetic", "live", "auto"])
    parser.add_argument("--tickers", nargs="*", default=TICKERS)
    parser.add_argument("--dates", nargs="*", default=DATES)
    parser.add_argument("--variant", default="full", help="Single variant (ignored if --variants is given).")
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        help="Several variants on the same cases (ablation), e.g. llm rag multi_agent "
        "multi_agent_verification full. Writes one file per variant plus "
        "reports/ablation_<source>_<date>.json.",
    )
    parser.add_argument("--out-prefix", default=None)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()

    os.environ["EQUITY_DATA_SOURCE"] = args.source
    os.environ.setdefault("EQUITY_DB_PATH", str(Path(tempfile.mkdtemp(prefix="bench-")) / "bench.db"))
    os.environ.setdefault("EQUITY_LLM_PROVIDER", "offline")
    import logging

    logging.disable(logging.WARNING)
    from agents.workflow import ResearchEngine
    from evaluation.benchmark_analysis import ablation_markdown, ablation_row, analyse
    from rag.evidence import resolve_method
    from tools.sentiment import current_method_label

    engine = ResearchEngine()
    cases = [(t, d) for d in args.dates for t in args.tickers]
    variants = args.variants or [args.variant]
    label = "real" if args.source == "local" else args.source
    combined = []
    summary: dict = {}
    for variant in variants:
        started = time.time()
        rows, errors = run_cases(engine, cases, variant)
        summary = analyse(rows, n_boot=args.bootstrap)
        method, repo = resolve_method()
        summary.update(
            {
                "source": args.source,
                "variant": variant,
                "tickers": args.tickers,
                "dates": args.dates,
                "n_cases": len(cases),
                "n_errors": len(errors),
                "errors": errors,
                "configured_verifier": f"{method} ({repo})" if repo else method,
                "sentiment_method": current_method_label(),
                "run_date": date.today().isoformat(),
                "wall_seconds": round(time.time() - started, 1),
            }
        )
        if args.out_prefix:
            prefix = Path(args.out_prefix if len(variants) == 1 else f"{args.out_prefix}_{variant}")
        else:
            name = f"benchmark_{label}_{date.today()}" + ("" if len(variants) == 1 else f"_{variant}")
            prefix = ROOT / "reports" / name
        write_outputs(prefix, summary, rows)
        combined.append(ablation_row(variant, summary))
        print(f"Wrote {prefix.with_suffix('.json')} and .csv")
    if len(variants) > 1:
        path = ROOT / "reports" / f"ablation_{label}_{date.today()}.json"
        if args.out_prefix:
            path = Path(f"{args.out_prefix}_ablation.json")
        payload = {"source": args.source, "n_cases": len(cases), "rows": combined}
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(ablation_markdown(combined))
        print(f"Wrote {path}")
    else:
        print(json.dumps({k: v for k, v in summary.items() if k != "errors"}, indent=2, default=str)[:4000])


if __name__ == "__main__":
    main()
