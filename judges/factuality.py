"""Factuality judge."""

from __future__ import annotations

from datetime import date

from core.schemas import JudgeScore, ResearchReport
from core.utils import clamp
from agents.base import ResearchContext


def evaluate(ctx: ResearchContext, report: ResearchReport) -> JudgeScore:
    summary = ctx.verification_summary or {}
    numeric_accuracy = float(summary.get("numeric_accuracy", 0.0))
    claim_support = float(summary.get("claim_support_rate", 0.0))
    numeric_claims = [c for c in report.claims if c.claim_type == "numeric"]
    supported_numeric = [c for c in numeric_claims if c.verified]

    # Date validity: no claim may reference a future date.
    future_dates = []
    for event in report.events:
        if event.date > report.as_of:
            future_dates.append(f"event {event.event} dated {event.date}")
    date_score = 1.0 if not future_dates else 0.0

    # Company identity facts.
    profile = ctx.profile
    company_ok = bool(report.company_name) and report.company_name == profile.get("name")
    identity_score = 1.0 if company_ok else 0.5

    unsupported = [c.text for c in numeric_claims if not c.verified]
    score = 100 * (
        0.55 * numeric_accuracy
        + 0.25 * claim_support
        + 0.10 * date_score
        + 0.10 * identity_score
    )
    if not numeric_claims:
        score = 50.0
    rationale = (
        f"{len(supported_numeric)}/{len(numeric_claims)} numeric claims supported; "
        f"claim support rate {claim_support*100:.1f}%; "
        + ("no future-dated events." if not future_dates else f"{len(future_dates)} future-dated events.")
    )
    return JudgeScore(
        judge="factuality",
        score=round(clamp(score, 0, 100), 2),
        rationale=rationale,
        details={
            "numeric_claims": len(numeric_claims),
            "supported_numeric": len(supported_numeric),
            "unsupported_numeric": unsupported[:10],
            "future_dates": future_dates,
            "company_identity_ok": company_ok,
        },
        metrics={
            "numeric_accuracy": round(numeric_accuracy, 4),
            "claim_support_rate": round(claim_support, 4),
            "date_validity": date_score,
        },
    )
