"""Point-in-time / look-ahead leakage auditing."""

from __future__ import annotations

from datetime import date
from typing import Any

from data import providers
from core.utils import dumps


def temporal_audit(ticker: str, as_of: date) -> dict[str, Any]:
    """Verify that every data source respects the analysis date."""
    checks: dict[str, Any] = {}
    leakage = False

    frame = providers.get_price_frame(ticker, as_of)
    if not frame.empty:
        max_price_date = max(frame["date"])
        checks["prices"] = {
            "max_date": str(max_price_date),
            "ok": max_price_date <= as_of,
            "rows": len(frame),
        }
        leakage = leakage or max_price_date > as_of
    else:
        checks["prices"] = {"ok": False, "reason": "no price data"}

    financials = providers.get_financials(ticker, as_of)
    max_filed = max(
        ((p.filed_at or p.period_end) for p in financials.periods), default=None
    )
    checks["financials"] = {
        "max_filed_at": str(max_filed) if max_filed else None,
        "ok": max_filed is None or max_filed <= as_of,
        "periods": len(financials.periods),
        "source": financials.source,
    }
    leakage = leakage or (max_filed is not None and max_filed > as_of)

    documents = providers.get_documents(ticker, as_of)
    max_doc_date = max((d["published_at"] for d in documents), default=None)
    checks["filings"] = {
        "max_published_at": str(max_doc_date) if max_doc_date else None,
        "ok": max_doc_date is None or max_doc_date <= as_of,
        "documents": len(documents),
    }
    leakage = leakage or (max_doc_date is not None and max_doc_date > as_of)

    news = providers.get_news_items(ticker, as_of)
    max_news_date = max((n["date"] for n in news), default=None)
    checks["news"] = {
        "max_date": str(max_news_date) if max_news_date else None,
        "ok": max_news_date is None or max_news_date <= as_of,
        "items": len(news),
    }
    leakage = leakage or (max_news_date is not None and max_news_date > as_of)

    return {
        "ticker": ticker.upper(),
        "as_of": as_of.isoformat(),
        "leakage_detected": leakage,
        "temporal_robustness": 0.0 if leakage else 1.0,
        "checks": checks,
        "data_fingerprint": providers.data_fingerprint(ticker, as_of),
    }


def assert_no_lookahead(ticker: str, as_of: date) -> None:
    audit = temporal_audit(ticker, as_of)
    if audit["leakage_detected"]:
        raise AssertionError(f"Look-ahead leakage detected: {dumps(audit)}")
