"""Debate / critique agent."""

from __future__ import annotations

from core.schemas import DebateCritique
from core.utils import clamp
from agents.base import ResearchContext, trace_output


def run(ctx: ResearchContext) -> DebateCritique:
    with ctx.tracker.trace("debate", "Critique bull and bear theses") as trace:
        bull = ctx.bull
        bear = ctx.bear
        strong: list[str] = []
        weak: list[str] = []
        unsupported: list[str] = []
        contradictions: list[str] = []
        missing: list[str] = []
        assumptions: list[str] = []

        for label, thesis in (("Bull", bull), ("Bear", bear)):
            if thesis is None:
                continue
            for point in thesis.points:
                if point.evidence and point.strength >= 0.6:
                    strong.append(f"{label}: {point.claim}")
                elif point.strength < 0.45:
                    weak.append(f"{label}: {point.claim}")
                if not point.evidence:
                    unsupported.append(f"{label}: {point.claim}")

        assessments = ctx.assessments
        fundamental = assessments.get("Fundamental", {})
        technical = assessments.get("Technical", {})
        valuation = assessments.get("Valuation", {})
        risk = assessments.get("Risk", {})
        news = assessments.get("News", {})
        if fundamental.get("stance") == "positive" and valuation.get("stance") == "negative":
            contradictions.append(
                "Fundamentals are positive while relative valuation is unattractive; good businesses can still be poor entries at the wrong price."
            )
        if technical.get("stance") == "positive" and risk.get("stance") == "elevated":
            contradictions.append(
                "Price momentum is constructive while the risk agent flags elevated risk; momentum may be ignoring balance-sheet or regulatory exposure."
            )
        if news.get("stance") == "positive" and fundamental.get("stance") == "negative":
            contradictions.append(
                "Recent news sentiment is positive but fundamentals are weak; headline sentiment may be transient."
            )
        if bull and bear:
            spread = abs(bull.confidence - bear.confidence)
            if spread < 0.08:
                contradictions.append(
                    f"Bull and bear confidence are nearly equal ({bull.confidence:.2f} vs {bear.confidence:.2f}), so the evidence does not support a high-conviction directional call."
                )

        if not ctx.events:
            missing.append("No news events were available, so event risk may be understated.")
        if len(ctx.financials.periods) < 8 if ctx.financials else True:
            missing.append("Fewer than eight quarters of statements limit trend and seasonality analysis.")
        missing.extend(
            [
                "Segment-level revenue and margin disclosure is not modeled.",
                "Consensus estimates and management guidance are not included.",
                "Short interest, insider transactions and options positioning are not included.",
                "Supply-chain and customer-level data are only available through filing text.",
            ]
        )
        assumptions.extend(
            [
                "Recent revenue growth and margins are representative of the next twelve months.",
                "The current valuation multiple is an appropriate anchor for the forecast period.",
                "No major acquisition, regulatory action or capital-structure change is assumed.",
            ]
        )

        resolution = (
            f"Both sides are evidence-grounded but disagree mainly on durability: the bull case emphasizes "
            f"growth, margins and cash generation, while the bear case emphasizes valuation, competition and "
            f"execution. The balance of evidence implies a {ctx.assessments.get('Fundamental', {}).get('stance', 'neutral')} "
            f"fundamental view with a {ctx.assessments.get('Valuation', {}).get('stance', 'neutral')} valuation signal. "
            "We preserve this disagreement rather than forcing a single narrative."
        )
        summary, response = ctx.llm.narrate(
            "You are a research editor. Critique the two theses using only the supplied facts. "
            "Do not add new factual claims.",
            f"Bull: {bull.summary if bull else ''}\nBear: {bear.summary if bear else ''}\n"
            f"Assessments: {assessments}\nContradictions: {contradictions}\nMissing: {missing}",
            resolution,
        )
        ctx.tracker.record_llm(response)

        critique = DebateCritique(
            strong_arguments=strong[:8],
            weak_arguments=weak[:8],
            unsupported_claims=unsupported[:8],
            contradictions=contradictions,
            missing_information=missing,
            key_assumptions=assumptions,
            resolution=summary,
        )
        ctx.debate = critique

        body = (
            f"{summary}\n\n### Strong arguments\n"
            + ("\n".join(f"- {x}" for x in critique.strong_arguments) or "- None met the evidence threshold.")
            + "\n\n### Weak or low-confidence arguments\n"
            + ("\n".join(f"- {x}" for x in critique.weak_arguments) or "- None.")
            + "\n\n### Unsupported claims\n"
            + ("\n".join(f"- {x}" for x in critique.unsupported_claims) or "- None identified.")
            + "\n\n### Contradictions and tensions\n"
            + ("\n".join(f"- {x}" for x in critique.contradictions) or "- No direct contradictions identified.")
            + "\n\n### Missing information\n"
            + "\n".join(f"- {x}" for x in critique.missing_information)
            + "\n\n### Key assumptions\n"
            + "\n".join(f"- {x}" for x in critique.key_assumptions)
        )
        ctx.add_section("debate", "Debate & Critique", body, [])
        trace_output(
            trace,
            f"{len(strong)} strong points, {len(weak)} weak points, {len(contradictions)} contradictions.",
            strong=len(strong),
            weak=len(weak),
        )
        return critique
