#!/usr/bin/env python
"""Build the claim/evidence sample used to measure verifier accuracy.

Runs the research pipeline on a fixed set of (source, ticker, date) cases, collects every
claim that cites a text chunk (news / filing / earnings), and adds constructed negatives:

- swap:   the claim paired with a *different* chunk cited in the same run
- number: one number in the claim changed so it no longer matches the evidence
- date:   the "reported on" date shifted by 45 days

Pipeline pairs get ``label: null`` and must be labeled (see evaluation/labels/README.md).
Constructed negatives are labeled ``not_supported`` by construction.

    python scripts/build_claim_sample.py            # writes evaluation/labels/claims_unlabeled.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CASES = [
    ("local", "NVDA", "2019-06-28"),
    ("local", "TSLA", "2019-12-31"),
    ("local", "GOOGL", "2019-06-28"),
    ("local", "AVGO", "2018-12-31"),
    ("local", "AMD", "2020-03-31"),
    ("local", "AAPL", "2020-06-01"),
    ("synthetic", "AAPL", "2024-06-28"),
    ("synthetic", "MSFT", "2023-06-30"),
    ("synthetic", "NVDA", "2022-06-30"),
]
ISO = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
NUMBER = re.compile(r"(?<![\w.-])(\$?)(\d+(?:\.\d+)?)(%?)")


def _perturb_number(text: str, evidence: str) -> str | None:
    from rag.nli import checkable_text

    # Only numbers the verifier actually checks: system annotations (sentiment scores) are
    # stripped before verification, so changing them would not make a real negative.
    core = checkable_text(text)
    offset = text.find(core)
    if offset < 0:
        return None
    masked = " " * offset + ISO.sub(lambda m: "#" * len(m.group(0)), core)
    for match in NUMBER.finditer(masked):
        raw = match.group(2)
        value = float(raw)
        if value in (1, 2, 3, 4) and not match.group(1) and not match.group(3):
            continue  # skip "Q3", "3 analysts" style small counts
        new = value * 1.6 + 7
        new_raw = f"{new:.{len(raw.split('.')[1])}f}" if "." in raw else str(int(round(new)))
        if new_raw in evidence:
            continue
        return text[: match.start(2)] + new_raw + text[match.end(2) :]
    return None


def _shift_date(text: str) -> str | None:
    match = ISO.search(text)
    if not match:
        return None
    shifted = date.fromisoformat(match.group(1)) + timedelta(days=45)
    return text[: match.start(1)] + shifted.isoformat() + text[match.end(1) :]


def collect(source: str, ticker: str, as_of: str) -> list[dict]:
    os.environ["EQUITY_DATA_SOURCE"] = source
    from core.config import reload_settings

    reload_settings()
    from agents.workflow import run_research
    from rag.store import VectorStore

    report = run_research(ticker, as_of, persist=False)
    store = VectorStore()
    rows = []
    for claim in report.claims:
        for citation in claim.citations:
            if citation.doc_type == "computed" or not citation.chunk_id:
                continue
            chunk = store.get_chunk(citation.chunk_id)
            if not chunk:
                continue
            rows.append(
                {
                    "case": f"{source}:{ticker}:{as_of}",
                    "claim": claim.text,
                    "claim_type": claim.claim_type,
                    "claim_value": claim.value,
                    "doc_type": citation.doc_type,
                    "evidence": chunk["text"],
                    "published": (chunk.get("published_at") or "")[:10] or None,
                    "quote": citation.quote or "",
                    "origin": "pipeline",
                    "label": None,
                    "label_source": None,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "evaluation" / "labels" / "claims_unlabeled.jsonl"))
    args = parser.parse_args()

    os.environ["EQUITY_DB_PATH"] = str(Path(tempfile.mkdtemp()) / "sample.db")
    os.environ["EQUITY_LLM_PROVIDER"] = "offline"
    os.environ["EQUITY_VERIFIER"] = "lexical"  # only collecting pairs here
    os.environ["EQUITY_SENTIMENT"] = "lexical"

    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for source, ticker, as_of in CASES:
        rows = collect(source, ticker, as_of)
        pipeline = []
        for row in rows:
            key = (row["claim"], row["evidence"])
            if key in seen:
                continue
            seen.add(key)
            pipeline.append(row)
        out.extend(pipeline)
        # Constructed negatives (labels known by construction).
        for i, row in enumerate(pipeline):
            # Different content, not just a different filing with the same boilerplate.
            def _shape(text: str) -> str:
                return re.sub(r"[\d.,$%x]+", "", text)

            others = [r for r in pipeline if _shape(r["evidence"]) != _shape(row["evidence"])]
            if others and i % 2 == 0:
                other = others[(i * 7) % len(others)]
                out.append({**row, "evidence": other["evidence"], "published": other["published"],
                            "quote": other["quote"], "origin": "swap", "label": "not_supported",
                            "label_source": "construction"})
            changed = _perturb_number(row["claim"], row["evidence"])
            if changed and i % 2 == 1:
                out.append({**row, "claim": changed, "claim_value": None, "origin": "number",
                            "label": "not_supported", "label_source": "construction"})
            shifted = _shift_date(row["claim"])
            if shifted and i % 3 == 0:
                out.append({**row, "claim": shifted, "origin": "date", "label": "not_supported",
                            "label_source": "construction"})
        print(f"{source}:{ticker}:{as_of}: {len(pipeline)} pipeline pairs")

    for index, row in enumerate(out):
        row["id"] = f"c{index:04d}"
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in out:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    by_origin: dict[str, int] = {}
    for row in out:
        by_origin[row["origin"]] = by_origin.get(row["origin"], 0) + 1
    print(f"Wrote {len(out)} pairs to {path}: {by_origin}")


if __name__ == "__main__":
    main()
