"""Completeness judge using a predefined checklist."""

from __future__ import annotations

from core.schemas import JudgeScore, ResearchReport
from core.utils import clamp
from agents.base import ResearchContext


REQUIRED_SECTIONS = {
    "fundamental": "Fundamentals",
    "valuation": "Valuation",
    "technical": "Technical Analysis",
    "news": "News",
    "peer": "Competitors / peers",
    "risks": "Risks",
    "bull": "Bull case",
    "bear": "Bear case",
    "evidence": "Evidence",
    "uncertainty": "Uncertainty",
    "debate": "Debate / critique",
    "assumptions": "Assumptions",
    "confidence": "Confidence estimates",
    "executive_summary": "Executive summary",
    "company_overview": "Company overview",
}


def evaluate(ctx: ResearchContext, report: ResearchReport) -> JudgeScore:
    checks: dict[str, bool] = {}
    sections = {section.key: section for section in report.sections}
    for key, label in REQUIRED_SECTIONS.items():
        section = sections.get(key)
        body = (section.body if section else "").strip()
        checks[label] = bool(body) and body not in ("_Not available._", "Verification is pending.", "Judging is pending.")

    structured = {
        "financial metrics (>=10)": len([m for m in (report.fundamentals.metrics if report.fundamentals else []) if m.value is not None]) >= 10,
        "technical indicators (>=8)": len([v for v in (report.technical.indicators if report.technical else {}).values() if v is not None]) >= 8,
        "peer comparison (>=2)": len(report.peers.rows if report.peers else []) >= 2,
        "news events (>=1)": len(report.events) >= 1,
        "risks (>=3)": len(report.risks) >= 3,
        "bull points (>=2)": bool(report.bull and len(report.bull.points) >= 2),
        "bear points (>=2)": bool(report.bear and len(report.bear.points) >= 2),
        "claims (>=10)": len(report.claims) >= 10,
        "citations (>=5)": len(report.citations) >= 5,
        "confidence estimates (>=4)": len(report.confidence_estimates) >= 4,
        "uncertainty discussion": bool(report.debate and report.debate.missing_information),
    }
    checks.update(structured)
    completed = sum(1 for ok in checks.values() if ok)
    total = len(checks)
    score = 100 * completed / total
    missing = [name for name, ok in checks.items() if not ok]
    rationale = f"{completed}/{total} completeness requirements met."
    return JudgeScore(
        judge="completeness",
        score=round(clamp(score, 0, 100), 2),
        rationale=rationale,
        details={"checks": checks, "missing": missing},
        metrics={"completeness": round(completed / total, 4), "requirements_met": completed, "requirements_total": total},
    )
