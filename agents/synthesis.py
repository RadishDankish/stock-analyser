"""Synthesis agent: combine verified analysis into a structured report."""

from __future__ import annotations

import statistics

from core.utils import clamp, fmt_pct
from agents.base import ResearchContext, trace_output


WEIGHTS = {
    "Fundamental": 0.35,
    "Valuation": 0.20,
    "Technical": 0.15,
    "Risk": 0.18,
    "News": 0.12,
}


def _rating(score: float) -> str:
    if score >= 65:
        return "Buy"
    if score <= 40:
        return "Sell"
    return "Hold"


def run(ctx: ResearchContext) -> dict:
    with ctx.tracker.trace("synthesis", "Synthesize final research report") as trace:
        assessments = ctx.assessments
        weighted = 0.0
        weight_used = 0.0
        for area, weight in WEIGHTS.items():
            if area in assessments:
                weighted += assessments[area]["score"] * weight
                weight_used += weight
        overall = weighted / weight_used if weight_used else 50.0
        rating = _rating(overall)

        confidences = [a["confidence"] for a in assessments.values()]
        base_conf = sum(confidences) / len(confidences) if confidences else 0.5
        stance_values: list[float] = []
        for area in ("Fundamental", "Technical", "Valuation", "Risk", "News"):
            stance = assessments.get(area, {}).get("stance")
            stance_values.append(
                1.0
                if stance in ("positive", "contained")
                else -1.0
                if stance in ("negative", "elevated")
                else 0.0
            )
        disagreement = statistics.pstdev(stance_values) if len(stance_values) > 1 else 0.0
        confidence = clamp(base_conf - disagreement * 0.18, 0.15, 0.92)

        metrics = ctx.metrics
        growth = metrics.growth.get("revenue_yoy") if metrics else None
        gross = metrics.value("Gross Margin") if metrics else None
        operating = metrics.value("Operating Margin") if metrics else None
        fcf = metrics.value("FCF Margin") if metrics else None
        pe = metrics.value("P/E") if metrics else None
        tech = ctx.technical
        risk_avg = sum(r.severity for r in ctx.risks) / max(len(ctx.risks), 1) if ctx.risks else 0.5

        fallback_summary = (
            f"We rate {ctx.ticker} **{rating}** with {confidence*100:.0f}% confidence as of {ctx.as_of}. "
            f"The fundamental picture is {assessments.get('Fundamental', {}).get('stance', 'neutral')} "
            f"(revenue growth {fmt_pct(growth)}, operating margin {fmt_pct(operating)}, FCF margin {fmt_pct(fcf)}), "
            f"while valuation is {assessments.get('Valuation', {}).get('stance', 'neutral')} at {pe:.1f}x earnings. "
            f"Technicals are {assessments.get('Technical', {}).get('stance', 'neutral')} and average risk severity is {risk_avg:.2f}. "
            f"The bull and bear cases disagree on the durability of growth and margins; both are preserved in this report."
            if pe is not None and growth is not None
            else f"We rate {ctx.ticker} **{rating}** with {confidence*100:.0f}% confidence as of {ctx.as_of}."
        )
        summary, response = ctx.llm.narrate(
            "You are the lead research analyst. Write a 4-6 sentence executive summary using ONLY the supplied "
            "assessments and metrics. Preserve disagreements. Do not invent facts or sources.",
            f"Ticker: {ctx.ticker}\nAs of: {ctx.as_of}\nRating: {rating}\nOverall score: {overall:.1f}\n"
            f"Assessments: {assessments}\nMetrics: growth={growth}, gross_margin={gross}, "
            f"operating_margin={operating}, fcf_margin={fcf}, pe={pe}\nRisk severity avg: {risk_avg}\n"
            f"Technical: {tech.summary if tech else 'n/a'}\nFallback: {fallback_summary}",
            fallback_summary,
        )
        ctx.tracker.record_llm(response)
        ctx.metadata.update(
            {
                "rating": rating,
                "overall_score": round(overall, 2),
                "confidence": round(confidence, 3),
                "disagreement": round(disagreement, 3),
            }
        )

        ctx.add_section("executive_summary", "Executive Summary", summary, [])
        ctx.add_section(
            "assumptions",
            "Important Assumptions",
            "\n".join(f"- {item}" for item in (ctx.debate.key_assumptions if ctx.debate else [])),
            [],
        )
        uncertainty_items = list(ctx.debate.missing_information) if ctx.debate else []
        uncertainty_items.extend(
            [
                f"Model confidence is {confidence*100:.0f}%; this is an estimate, not a guarantee.",
                "Valuation is sensitive to the discount rate, terminal growth and earnings revisions.",
                (
                    f"News sentiment ({(ctx.news_summary or {}).get('method', 'unknown')}) scores headlines only "
                    "and may miss context or second-order effects."
                ),
            ]
        )
        ctx.add_section(
            "uncertainty",
            "Areas of Uncertainty",
            "\n".join(f"- {item}" for item in uncertainty_items),
            [],
        )
        conf_rows = "\n".join(
            f"| {c.area} | {c.stance} | {c.confidence*100:.0f}% | {c.rationale} |"
            for c in ctx.confidence
        )
        ctx.add_section(
            "confidence",
            "Confidence Estimates",
            f"| Area | Stance | Confidence | Rationale |\n|---|---|---:|---|\n{conf_rows}\n\n"
            f"Overall research confidence is **{confidence*100:.0f}%**. Confidence is reduced when agents disagree.",
            [],
        )
        ctx.add_section("evidence", "Evidence & Verification", "Verification is pending.", [])
        ctx.add_section("evaluation", "Evaluation Scores", "Judging is pending.", [])
        trace_output(
            trace,
            f"Rating={rating}, overall={overall:.1f}, confidence={confidence:.2f}.",
            rating=rating,
            overall=round(overall, 2),
        )
        return {
            "rating": rating,
            "overall_score": round(overall, 2),
            "confidence": round(confidence, 3),
            "executive_summary": summary,
        }
