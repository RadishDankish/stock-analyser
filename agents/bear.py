"""Bear-case agent."""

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
    with ctx.tracker.trace("bear", f"Construct bear thesis for {ctx.ticker}") as trace:
        points: list[ThesisPoint] = []
        metrics = ctx.metrics
        growth = metrics.growth.get("revenue_yoy") if metrics else None
        gross = metrics.value("Gross Margin") if metrics else None
        operating = metrics.value("Operating Margin") if metrics else None
        fcf_margin = metrics.value("FCF Margin") if metrics else None
        debt = metrics.value("Debt / Equity") if metrics else None
        pe = metrics.value("P/E") if metrics else None
        ps = metrics.value("P/S") if metrics else None
        ev_ebitda = metrics.value("EV/EBITDA") if metrics else None
        peer_pe = peer_ev = None
        if ctx.peers:
            pe_values = [r.pe for r in ctx.peers.rows if not r.is_primary and r.pe is not None]
            ev_values = [r.ev_ebitda for r in ctx.peers.rows if not r.is_primary and r.ev_ebitda is not None]
            peer_pe = sum(pe_values) / len(pe_values) if pe_values else None
            peer_ev = sum(ev_values) / len(ev_values) if ev_values else None
        tech = ctx.technical

        # Growth deceleration.
        if growth is not None and growth < 0.12:
            metric = metrics.get("Revenue Growth YoY") if metrics else None
            citations = [ctx.evidence.citation_from_metric(metric)] if metric else []
            _add_point(
                ctx,
                points,
                f"Revenue growth of {fmt_pct(growth)} leaves little room for disappointment relative to the valuation.",
                citations,
                clamp(0.7 - growth, 0.3, 0.85),
            )
        # Valuation risk.
        if pe is not None and ((peer_pe and pe > peer_pe * 1.15) or pe > 30):
            citations = [ctx.evidence.computed_citation("P/E", pe, "x", ctx.as_of.isoformat())]
            if peer_pe:
                spread = abs(pe / peer_pe - 1)
                premium_text = (
                    f", a {spread*100:.1f}% {'premium' if pe >= peer_pe else 'discount'} to the peer average of {peer_pe:.1f}x"
                )
            else:
                premium_text = ""
            _add_point(
                ctx,
                points,
                f"The stock trades at {pe:.1f}x TTM earnings{premium_text}; multiple compression is a key downside risk.",
                citations,
                clamp(0.45 + (pe / max(peer_pe or 30, 1) - 1) * 0.4, 0.3, 0.9),
            )
        if ev_ebitda is not None and ev_ebitda > 18:
            citations = [ctx.evidence.computed_citation("EV/EBITDA", ev_ebitda, "x", ctx.as_of.isoformat())]
            _add_point(
                ctx,
                points,
                f"EV/EBITDA of {ev_ebitda:.1f}x requires sustained high growth and margins to be justified.",
                citations,
                0.6,
            )
        # Margin and cash risk.
        if operating is not None and operating < 0.2:
            citations = [ctx.evidence.computed_citation("Operating Margin", operating, "pct", ctx.as_of.isoformat())]
            _add_point(
                ctx,
                points,
                f"An operating margin of {fmt_pct(operating)} provides a thin buffer against cost inflation or price competition.",
                citations,
                0.55,
            )
        if fcf_margin is not None and fcf_margin < 0.1:
            citations = [ctx.evidence.computed_citation("FCF Margin", fcf_margin, "pct", ctx.as_of.isoformat())]
            _add_point(
                ctx,
                points,
                f"Free-cash-flow margin of {fmt_pct(fcf_margin)} limits flexibility for buybacks, debt reduction or reinvestment.",
                citations,
                0.55,
            )
        # Leverage.
        if debt is not None and debt > 1.0:
            citations = [ctx.evidence.computed_citation("Debt / Equity", debt, "x", ctx.as_of.isoformat())]
            _add_point(
                ctx,
                points,
                f"Debt/equity of {debt:.2f}x increases sensitivity to higher interest rates and refinancing conditions.",
                citations,
                clamp(0.4 + debt * 0.15, 0.35, 0.85),
            )
        # Competition / regulatory from filing.
        for query, text, strength in [
            (
                "competition intense pricing pressure market share",
                "Competition could pressure pricing, market share and gross margins.",
                0.65,
            ),
            (
                "regulatory scrutiny compliance costs laws",
                "Regulatory scrutiny and compliance costs could constrain growth or increase expenses.",
                0.55,
            ),
            (
                "customer concentration significant customers",
                "Customer concentration means the loss of a major customer could materially reduce revenue.",
                0.5,
            ),
        ]:
            citation = ctx.evidence.retrieve_citation(query, doc_types=["10-K", "10-Q", "earnings"], k=1)
            if citation:
                _add_point(ctx, points, text, [citation], strength)
        # Negative news.
        negative_events = [e for e in ctx.events if e.potential_impact == "negative"][:2]
        for event in negative_events:
            _add_point(
                ctx,
                points,
                f"Negative event: {event.event} ({event.date}) with sentiment {event.sentiment:+.2f}.",
                event.citations,
                0.45,
            )
        # Technical weakness.
        if tech and tech.score < 45:
            citations = [ctx.evidence.computed_citation("Technical score", tech.score, "score", ctx.as_of.isoformat())]
            _add_point(
                ctx,
                points,
                f"Technical conditions are weak: score {tech.score:.0f}/100, trend {tech.trend}, momentum {tech.momentum}.",
                citations,
                0.5,
            )

        strength = sum(p.strength for p in points) / max(len(points), 1)
        confidence = clamp(0.35 + strength * 0.5, 0.2, 0.9)
        fallback_summary = (
            f"The bear case centres on {len(points)} points: revenue growth of {fmt_pct(growth)}, "
            f"an operating margin of {fmt_pct(operating)}, and a valuation of {pe:.1f}x earnings and {ps:.1f}x sales. "
            f"Competition, margin pressure and multiple compression are the main downside drivers."
            if pe is not None and ps is not None
            else f"The bear case rests on {len(points)} evidence-backed concerns."
        )
        summary, response = ctx.llm.narrate(
            "You are a skeptical analyst. Write a concise bear case using ONLY the supplied facts. "
            "Do not invent numbers, dates or sources.",
            f"Ticker: {ctx.ticker}\nAs of: {ctx.as_of}\nFacts: growth={growth}, operating_margin={operating}, "
            f"fcf_margin={fcf_margin}, debt={debt}, pe={pe}, ps={ps}, ev_ebitda={ev_ebitda}, "
            f"technical_score={tech.score if tech else None}.\nFallback text: {fallback_summary}",
            fallback_summary,
        )
        ctx.tracker.record_llm(response)
        headline = f"{ctx.ticker}: valuation and execution risks challenge the current narrative"
        thesis = Thesis(
            stance="bear",
            headline=headline,
            summary=summary,
            points=points,
            catalysts=[
                "Revenue deceleration",
                "Margin compression",
                "Competitive or regulatory action",
                "Multiple compression",
            ],
            risks_to_thesis=[
                "Growth re-accelerates and margins expand",
                "New products expand the addressable market",
                "Valuation is supported by faster earnings growth",
            ],
            confidence=round(confidence, 3),
        )
        ctx.bear = thesis
        ctx.assess("Bear case", "negative", strength * 100, confidence, f"{len(points)} points; average strength {strength:.2f}.")
        body = (
            f"**{headline}**\n\n{summary}\n\n### Supporting points\n"
            + "\n".join(f"- {p.claim} *(strength {p.strength:.2f})*" for p in points)
            + "\n\n### Catalysts\n" + "\n".join(f"- {c}" for c in thesis.catalysts)
            + "\n\n### Risks to the bear thesis\n" + "\n".join(f"- {r}" for r in thesis.risks_to_thesis)
        )
        ctx.add_section("bear", "Bear Case", body, [c for p in points for c in p.evidence])
        trace_output(trace, f"Bear case with {len(points)} points; confidence={confidence:.2f}.", points=len(points))
        return thesis
