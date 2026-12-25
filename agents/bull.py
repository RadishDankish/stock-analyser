"""Bull-case agent."""

from __future__ import annotations

from core.schemas import Citation, Claim, Thesis, ThesisPoint
from core.utils import clamp, fmt_pct
from agents.base import ResearchContext, trace_output


def _add_point(
    ctx: ResearchContext,
    points: list[ThesisPoint],
    text: str,
    citations: list[Citation],
    strength: float,
) -> None:
    ctx.add_claim(
        Claim(text=text, claim_type="thesis", citations=citations, confidence=clamp(strength, 0.1, 0.95))
    )
    points.append(ThesisPoint(claim=text, evidence=citations, strength=round(clamp(strength), 3)))


def run(ctx: ResearchContext) -> Thesis:
    with ctx.tracker.trace("bull", f"Construct bull thesis for {ctx.ticker}") as trace:
        points: list[ThesisPoint] = []
        metrics = ctx.metrics
        growth = metrics.growth.get("revenue_yoy") if metrics else None
        eps_growth = metrics.growth.get("eps_yoy") if metrics else None
        gross = metrics.value("Gross Margin") if metrics else None
        operating = metrics.value("Operating Margin") if metrics else None
        fcf_margin = metrics.value("FCF Margin") if metrics else None
        roic = metrics.value("ROIC") if metrics else None
        pe = metrics.value("P/E") if metrics else None
        peer_pe = None
        if ctx.peers:
            values = [r.pe for r in ctx.peers.rows if not r.is_primary and r.pe is not None]
            peer_pe = sum(values) / len(values) if values else None
        tech = ctx.technical
        news = ctx.events

        # Growth engine.
        if growth is not None and growth > 0:
            metric = metrics.get("Revenue Growth YoY") if metrics else None
            citation = [ctx.evidence.citation_from_metric(metric)] if metric else []
            if ctx.financials:
                filing = ctx.evidence.retrieve_citation(
                    "revenue growth demand customers products", doc_types=["10-K", "10-Q", "earnings"], k=1
                )
                if filing:
                    citation.append(filing)
            _add_point(
                ctx,
                points,
                f"Revenue is growing {fmt_pct(growth)} year over year, supporting the view that demand remains intact.",
                citation,
                clamp(0.45 + growth * 2.0, 0.3, 0.9),
            )
        # Margin and cash generation.
        if gross is not None and operating is not None and operating > 0.12:
            citations = [ctx.evidence.computed_citation("Gross Margin", gross, "pct", ctx.as_of.isoformat())]
            citations.append(ctx.evidence.computed_citation("Operating Margin", operating, "pct", ctx.as_of.isoformat()))
            _add_point(
                ctx,
                points,
                f"Gross margin of {fmt_pct(gross)} and operating margin of {fmt_pct(operating)} provide room for earnings leverage.",
                citations,
                clamp(0.45 + operating, 0.3, 0.85),
            )
        if fcf_margin is not None and fcf_margin > 0:
            metric = metrics.get("FCF Margin") if metrics else None
            citations = [ctx.evidence.citation_from_metric(metric)] if metric else []
            _add_point(
                ctx,
                points,
                f"Free cash flow equals {fmt_pct(fcf_margin)} of revenue, funding reinvestment and shareholder returns.",
                citations,
                clamp(0.4 + fcf_margin * 2.0, 0.3, 0.9),
            )
        if roic is not None and roic > 0.08:
            metric = metrics.get("ROIC") if metrics else None
            citations = [ctx.evidence.citation_from_metric(metric)] if metric else []
            _add_point(
                ctx,
                points,
                f"ROIC of {fmt_pct(roic)} indicates attractive returns on invested capital.",
                citations,
                clamp(0.45 + roic * 2.0, 0.3, 0.9),
            )
        # Competitive position from filing.
        filing = ctx.evidence.retrieve_citation(
            "market leadership technology platform competitive advantage installed base",
            doc_types=["10-K", "earnings"],
            k=2,
        )
        if filing:
            _add_point(
                ctx,
                points,
                "The company describes durable competitive advantages in its primary filing, including technology, scale and customer relationships.",
                [filing],
                0.6,
            )
        # Technical momentum.
        if tech and tech.score >= 60:
            citations = [ctx.evidence.computed_citation("Technical score", tech.score, "score", ctx.as_of.isoformat())]
            _add_point(
                ctx,
                points,
                f"Price action is constructive: the technical score is {tech.score:.0f}/100 with a {tech.trend} trend.",
                citations,
                0.5,
            )
        # Valuation support.
        if pe is not None and peer_pe is not None and pe < peer_pe:
            citations = [ctx.evidence.computed_citation("P/E", pe, "x", ctx.as_of.isoformat())]
            _add_point(
                ctx,
                points,
                f"At {pe:.1f}x earnings the stock trades below the peer average of {peer_pe:.1f}x, offering relative value.",
                citations,
                0.55,
            )

        positive_events = [e for e in news if e.potential_impact == "positive"][:3]
        catalysts = [e.event for e in positive_events] or [
            "Sustained revenue growth",
            "Margin expansion",
            "Free-cash-flow conversion",
        ]
        for event in positive_events:
            _add_point(
                ctx,
                points,
                f"Catalyst: {event.event} ({event.date}) was reported with positive sentiment ({event.sentiment:+.2f}).",
                event.citations,
                0.45,
            )

        strength = sum(p.strength for p in points) / max(len(points), 1)
        confidence = clamp(0.35 + strength * 0.5, 0.2, 0.9)
        fallback_summary = (
            f"The bull case rests on {len(points)} evidence-backed points: revenue growth of {fmt_pct(growth)}, "
            f"operating margin of {fmt_pct(operating)}, and free-cash-flow margin of {fmt_pct(fcf_margin)}. "
            f"Key catalysts include {', '.join(catalysts[:3])}."
        )
        summary, response = ctx.llm.narrate(
            "You are a sell-side analyst. Write a concise bull case using ONLY the supplied facts. "
            "Do not invent numbers, dates or sources.",
            f"Ticker: {ctx.ticker}\nAs of: {ctx.as_of}\nFacts: growth={growth}, operating_margin={operating}, "
            f"fcf_margin={fcf_margin}, roic={roic}, pe={pe}, technical_score={tech.score if tech else None}, "
            f"catalysts={catalysts}.\nFallback text: {fallback_summary}",
            fallback_summary,
        )
        ctx.tracker.record_llm(response)
        headline = f"{ctx.ticker}: growth, margins and cash generation support a constructive view"
        thesis = Thesis(
            stance="bull",
            headline=headline,
            summary=summary,
            points=points,
            catalysts=catalysts,
            risks_to_thesis=[
                "Growth decelerates below expectations",
                "Margins compress on competition or input costs",
                "Multiple de-rates even if fundamentals hold",
            ],
            confidence=round(confidence, 3),
        )
        ctx.bull = thesis
        ctx.assess("Bull case", "positive", strength * 100, confidence, f"{len(points)} points; average strength {strength:.2f}.")
        body = (
            f"**{headline}**\n\n{summary}\n\n### Supporting points\n"
            + "\n".join(f"- {p.claim} *(strength {p.strength:.2f})*" for p in points)
            + f"\n\n### Catalysts\n" + "\n".join(f"- {c}" for c in catalysts)
            + "\n\n### Risks to the bull thesis\n" + "\n".join(f"- {r}" for r in thesis.risks_to_thesis)
        )
        ctx.add_section("bull", "Bull Case", body, [c for p in points for c in p.evidence])
        trace_output(trace, f"Bull case with {len(points)} points; confidence={confidence:.2f}.", points=len(points))
        return thesis
