"""Shared judge utilities and report assembly."""

from __future__ import annotations

from typing import Any

from core.config import get_settings
from core.schemas import (
    Claim,
    JudgeReport,
    JudgeScore,
    ResearchReport,
    ReportSection,
)
from agents.base import ResearchContext


SECTION_ORDER = [
    ("executive_summary", "Executive Summary"),
    ("company_overview", "Company Overview"),
    ("fundamental", "Fundamental Analysis"),
    ("valuation", "Valuation"),
    ("technical", "Technical Analysis"),
    ("peer", "Peer Comparison"),
    ("news", "Recent News & Events"),
    ("bull", "Bull Case"),
    ("bear", "Bear Case"),
    ("risks", "Key Risks"),
    ("debate", "Debate & Critique"),
    ("assumptions", "Important Assumptions"),
    ("uncertainty", "Areas of Uncertainty"),
    ("evidence", "Evidence & Verification"),
    ("confidence", "Confidence Estimates"),
    ("evaluation", "Evaluation Scores"),
]


def dedupe_claims(claims: list[Claim]) -> list[Claim]:
    seen: set[str] = set()
    out: list[Claim] = []
    for claim in claims:
        key = claim.text.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(claim)
    return out


def build_report(ctx: ResearchContext) -> ResearchReport:
    sections: list[ReportSection] = []
    for key, title in SECTION_ORDER:
        section = ctx.sections.get(key)
        if section is None:
            section = ReportSection(key=key, title=title, body="_Not available._")
        sections.append(section)
    claims = dedupe_claims(ctx.claims)
    citations = []
    seen = set()
    for claim in claims:
        for citation in claim.citations:
            if citation.id not in seen:
                seen.add(citation.id)
                citations.append(citation)
    rating = ctx.metadata.get("rating", "Hold")
    report = ResearchReport(
        ticker=ctx.ticker,
        company_name=ctx.profile.get("name", ctx.ticker),
        as_of=ctx.as_of,
        rating=rating,  # type: ignore[arg-type]
        stance=str(ctx.assessments.get("Fundamental", {}).get("stance", "neutral")),
        confidence=float(ctx.metadata.get("confidence", 0.5)),
        executive_summary=ctx.sections.get("executive_summary", ReportSection(key="", title="", body="")).body,
        sections=sections,
        fundamentals=ctx.metrics,
        technical=ctx.technical,
        peers=ctx.peers,
        events=ctx.events,
        risks=ctx.risks,
        bull=ctx.bull,
        bear=ctx.bear,
        debate=ctx.debate,
        claims=claims,
        citations=citations,
        confidence_estimates=ctx.confidence,
        plan=ctx.plan,
        metadata={
            **ctx.metadata,
            "assessments": ctx.assessments,
            "verification": ctx.verification_summary,
            "data_source": ctx.financials.source if ctx.financials else "unknown",
            "profile": ctx.profile,
        },
    )
    return report


def run_judges(ctx: ResearchContext, report: ResearchReport) -> JudgeReport:
    from judges.factuality import evaluate as factuality
    from judges.citation import evaluate as citation
    from judges.reasoning import evaluate as reasoning
    from judges.completeness import evaluate as completeness
    from judges.consistency import evaluate as consistency

    settings = get_settings()
    results = [
        factuality(ctx, report),
        citation(ctx, report),
        reasoning(ctx, report),
        completeness(ctx, report),
        consistency(ctx, report),
    ]
    weights = {
        "factuality": settings.judges.factuality_weight,
        "citation": settings.judges.citation_weight,
        "reasoning": settings.judges.reasoning_weight,
        "completeness": settings.judges.completeness_weight,
        "consistency": settings.judges.consistency_weight,
    }
    overall = 0.0
    total_weight = 0.0
    for score in results:
        weight = weights.get(score.judge, 0.0)
        score.weight = weight
        overall += score.score * weight
        total_weight += weight
    overall = overall / total_weight if total_weight else 0.0
    return JudgeReport(
        scores=results,
        overall=round(overall, 2),
        passed=overall >= settings.judges.pass_threshold,
    )


def judge_section(report: JudgeReport) -> str:
    rows = "\n".join(
        f"| {score.judge.title()} | {score.score:.1f} | {'pass' if score.passed else 'fail'} | {score.rationale} |"
        for score in report.scores
    )
    return (
        f"| Judge | Score | Result | Rationale |\n|---|---:|---|---|\n{rows}\n\n"
        f"**Overall judge score: {report.overall:.1f}/100** — "
        f"{'pass' if report.passed else 'below the pass threshold'}. "
        "Scores are automated evaluations (NLI where available, otherwise heuristics), not ground truth."
    )
