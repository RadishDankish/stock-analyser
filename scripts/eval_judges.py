#!/usr/bin/env python
"""Compare the lexical heuristics with NLI / FinBERT on the labeled samples.

    python scripts/eval_judges.py                 # writes evaluation/labels/results.json
    python scripts/eval_judges.py --only lexical  # no model needed

Labels: evaluation/labels/claims.jsonl and headline_sentiment.jsonl (see the README there).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _fmt(value) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=["lexical", "model"], default=None)
    parser.add_argument(
        "--second-opinion",
        action="store_true",
        help="Also score NLI + LLM second opinion (needs EQUITY_LLM_PROVIDER=openrouter and OPENROUTER_API_KEY).",
    )
    parser.add_argument("--out", default=str(ROOT / "evaluation" / "labels" / "results.json"))
    args = parser.parse_args()

    from evaluation.judge_accuracy import LABEL_DIR, evaluate_claims, evaluate_sentiment, load_jsonl

    claims = load_jsonl(LABEL_DIR / "claims.jsonl")
    headlines = load_jsonl(LABEL_DIR / "headline_sentiment.jsonl")
    claim_methods = {"lexical": ["lexical"], "model": ["nli"]}.get(args.only, ["lexical", "nli"])
    sentiment_methods = {"lexical": ["lexical"], "model": ["finbert"]}.get(args.only, ["lexical", "finbert"])

    results = {"date": date.today().isoformat(), "claims": {}, "sentiment": {}}
    print(f"Claim verification ({len(claims)} labeled pairs; positive class = not supported)")
    print("| Method | Accuracy | Balanced acc. | Catch rate (recall) | Precision | Supported kept |")
    print("|---|---:|---:|---:|---:|---:|")
    runs = [(m, False) for m in claim_methods]
    if args.second_opinion and "nli" in claim_methods:
        runs.append(("nli", True))
    for method, second in runs:
        result = evaluate_claims(claims, method, second_opinion=second)
        key = method + ("+second_opinion" if second else "")
        results["claims"][key] = result
        method = key
        o = result["overall"]
        print(
            f"| {method} | {_fmt(o['accuracy'])} | {_fmt(o['balanced_accuracy'])} | {_fmt(o['unsupported_recall'])} "
            f"| {_fmt(o['unsupported_precision'])} | {_fmt(o['supported_kept'])} |"
        )
    for method in results["claims"]:
        print(f"\n{method} by group:")
        for key, metrics in results["claims"][method]["groups"].items():
            print(f"  {key:28} n={metrics['n']:3}  acc={_fmt(metrics['accuracy'])}  {metrics['confusion']}")

    print(f"\nHeadline sentiment ({len(headlines)} labeled headlines)")
    print("| Method | Accuracy | Macro F1 |")
    print("|---|---:|---:|")
    for method in sentiment_methods:
        result = evaluate_sentiment(headlines, method)
        results["sentiment"][method] = result
        print(f"| {result['method']} | {_fmt(result['accuracy'])} | {_fmt(result['macro_f1'])} |")

    Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
