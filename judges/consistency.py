"""Consistency judge: are disagreements explicit and conclusions coherent?"""

from __future__ import annotations

from core.schemas import JudgeScore, ResearchReport
from core.utils import clamp
from agents.base import ResearchContext


def evaluate(ctx: ResearchContext, report: ResearchReport) -> JudgeScore:
    penalties = 0.0
    checks: list[dict] = []
    assessments = ctx.assessments

    # 1. Explicit disagreement handling.
    contradictions = ctx.debate.contradictions if ctx.debate else []
    debate_body = next((s.body for s in report.sections if s.key == "debate"), "")
    if contradictions:
        acknowledged = any(item[:40].lower() in debate_body.lower() for item in contradictions)
        checks.append({"check": "disagreements_preserved", "ok": acknowledged, "count": len(contradictions)})
        penalties += 0 if acknowledged else 15
    else:
        checks.append({"check": "disagreements_preserved", "ok": True, "count": 0})

    # 2. Rating vs fundamental and valuation signals.
    rating = report.rating
    fundamental = assessments.get("Fundamental", {}).get("stance", "neutral")
    valuation = assessments.get("Valuation", {}).get("stance", "neutral")
    risk = assessments.get("Risk", {}).get("stance", "moderate")
    if rating == "Buy":
        ok = fundamental != "negative"
    elif rating == "Sell":
        ok = fundamental != "positive"
    else:
        ok = True
    checks.append({"check": "rating_vs_fundamentals", "ok": ok, "rating": rating, "fundamental": fundamental})
    penalties += 0 if ok else 12

    if rating == "Buy" and valuation == "negative" and risk == "elevated":
        checks.append({"check": "rating_vs_risk_and_valuation", "ok": False})
        penalties += 8
    else:
        checks.append({"check": "rating_vs_risk_and_valuation", "ok": True})

    # 3. Both sides of the debate exist and are substantive.
    both_sides = bool(ctx.bull and ctx.bull.points and ctx.bear and ctx.bear.points)
    checks.append({"check": "both_theses_present", "ok": both_sides})
    penalties += 0 if both_sides else 15

    # 4. Executive summary should not contradict the rating.
    summary = (report.executive_summary or "").lower()
    if rating == "Buy" and "sell" in summary and "not a sell" not in summary:
        checks.append({"check": "summary_vs_rating", "ok": False})
        penalties += 12
    elif rating == "Sell" and "buy" in summary and "not a buy" not in summary:
        checks.append({"check": "summary_vs_rating", "ok": False})
        penalties += 12
    else:
        checks.append({"check": "summary_vs_rating", "ok": True})

    # 5. Evidence and numeric claims must not conflict with computed facts.
    mismatches = []
    if report.fundamentals:
        lookup = {m.name: m.value for m in report.fundamentals.metrics}
        for claim in report.claims:
            if claim.metric and claim.metric in lookup and claim.value is not None and lookup[claim.metric] is not None:
                expected = lookup[claim.metric]
                tolerance = max(abs(expected) * 0.02, 0.01)
                if abs(claim.value - expected) > tolerance:
                    mismatches.append(claim.text)
    checks.append({"check": "numeric_consistency", "ok": not mismatches, "mismatches": len(mismatches)})
    penalties += min(len(mismatches) * 3, 20)

    # 6. Agent stances should span more than one view when the evidence is mixed.
    stance_set = {a.get("stance") for a in assessments.values()}
    if len(stance_set) == 1 and len(assessments) >= 4:
        # Uniform agreement is allowed but slightly discounted: it can indicate
        # the analysis is not genuinely independent.
        checks.append({"check": "independent_views", "ok": False, "staces": list(stance_set)})
        penalties += 5
    else:
        checks.append({"check": "independent_views", "ok": True})

    failed = [c for c in checks if not c["ok"]]
    score = clamp(100 - penalties, 0, 100)
    rationale = f"{len(checks)-len(failed)}/{len(checks)} consistency checks passed."
    return JudgeScore(
        judge="consistency",
        score=round(score, 2),
        rationale=rationale,
        details={"checks": checks, "failed": failed, "numeric_mismatches": mismatches[:5]},
        metrics={"failed_checks": len(failed), "assessments": len(assessments)},
    )
