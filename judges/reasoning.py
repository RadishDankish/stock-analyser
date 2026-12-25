"""Reasoning judge: do conclusions follow from the evidence?"""

from __future__ import annotations

from core.schemas import JudgeScore, ResearchReport
from core.utils import clamp
from agents.base import ResearchContext


def _expected_stance(score: float, bull: float = 62, bear: float = 38) -> str:
    return "positive" if score >= bull else "negative" if score <= bear else "neutral"


def evaluate(ctx: ResearchContext, report: ResearchReport) -> JudgeScore:
    checks: list[dict] = []
    penalties = 0.0
    assessments = ctx.assessments
    metrics = ctx.metrics

    if metrics:
        growth = metrics.growth.get("revenue_yoy") or 0.0
        operating = metrics.value("Operating Margin") or 0.0
        roic = metrics.value("ROIC") or 0.0
        fcf = metrics.value("FCF Margin") or 0.0
        composite = 50 + clamp(growth * 180, -18, 22) + clamp((operating - 0.15) * 100, -10, 14)
        composite += clamp((roic - 0.10) * 120, -8, 14) + clamp((fcf - 0.08) * 120, -10, 12)
        expected = _expected_stance(composite)
        actual = assessments.get("Fundamental", {}).get("stance", "neutral")
        ok = expected == actual
        checks.append({"check": "fundamental_conclusion", "expected": expected, "actual": actual, "ok": ok})
        penalties += 0 if ok else 18

    technical = ctx.technical
    if technical:
        expected = _expected_stance(technical.score)
        actual = assessments.get("Technical", {}).get("stance", "neutral")
        ok = expected == actual
        checks.append({"check": "technical_conclusion", "expected": expected, "actual": actual, "ok": ok})
        penalties += 0 if ok else 12

    if ctx.peers:
        expected = _expected_stance(assessments.get("Valuation", {}).get("score", 50))
        actual = assessments.get("Valuation", {}).get("stance", "neutral")
        ok = expected == actual
        checks.append({"check": "valuation_conclusion", "expected": expected, "actual": actual, "ok": ok})
        penalties += 0 if ok else 12

    if ctx.risks:
        avg = sum(r.severity for r in ctx.risks) / len(ctx.risks)
        expected = "elevated" if avg > 0.55 else "moderate" if avg > 0.38 else "contained"
        actual = assessments.get("Risk", {}).get("stance", "moderate")
        ok = expected == actual
        checks.append({"check": "risk_conclusion", "expected": expected, "actual": actual, "ok": ok})
        penalties += 0 if ok else 10

    # Thesis quality: points should be evidence-backed.
    for label, thesis in (("bull", ctx.bull), ("bear", ctx.bear)):
        if thesis and thesis.points:
            supported = sum(1 for p in thesis.points if p.evidence)
            ratio = supported / len(thesis.points)
            checks.append({"check": f"{label}_evidence_support", "ratio": round(ratio, 3), "ok": ratio >= 0.6})
            penalties += 0 if ratio >= 0.6 else 10

    # Final rating must follow the weighted evidence score.
    overall = float(ctx.metadata.get("overall_score", 50))
    rating = report.rating
    expected_rating = "Buy" if overall >= 65 else "Sell" if overall <= 40 else "Hold"
    ok = rating == expected_rating
    checks.append({"check": "rating_from_score", "expected": expected_rating, "actual": rating, "ok": ok})
    penalties += 0 if ok else 15

    support = float((ctx.verification_summary or {}).get("claim_support_rate", 0))
    if support < 0.5:
        penalties += (0.5 - support) * 30
    score = clamp(100 - penalties, 0, 100)
    failed = [c for c in checks if not c.get("ok", False)]
    rationale = (
        f"{len(checks)-len(failed)}/{len(checks)} reasoning checks passed; "
        f"claim support rate is {support*100:.1f}%."
    )
    return JudgeScore(
        judge="reasoning",
        score=round(score, 2),
        rationale=rationale,
        details={"checks": checks, "failed": failed},
        metrics={"claim_support_rate": round(support, 4), "failed_checks": len(failed)},
    )
