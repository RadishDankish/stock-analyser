"""Ablation baselines: single-analyst with and without retrieval.

These are deliberately simpler than the multi-agent system.  They share the
deterministic data and metric layer so that differences in judge scores reflect
the analysis architecture rather than different numbers.
"""

from __future__ import annotations

from core.schemas import Claim, ConfidenceEstimate, NewsEvent, RiskItem, Thesis, ThesisPoint
from core.utils import clamp, fmt_pct
from data import providers
from rag.retrieval import retrieve
from tools.financial_data import compute_fundamental_metrics, get_peer_comparison
from tools.news import extract_events
from tools.technical_indicators import compute_technical_snapshot
from agents.base import ResearchContext, fundamental_section, trace_output


def run_baseline(ctx: ResearchContext, use_rag: bool) -> None:
    with ctx.tracker.trace("single_analyst", f"Single-analyst baseline (rag={use_rag})") as trace:
        ctx.profile = providers.get_company_profile(ctx.ticker, ctx.as_of)
        ctx.financials = providers.get_financials(ctx.ticker, ctx.as_of)
        ctx.metrics = compute_fundamental_metrics(ctx.ticker, ctx.as_of, ctx.financials)
        ctx.technical = compute_technical_snapshot(ctx.ticker, ctx.as_of)
        ctx.peers = get_peer_comparison(ctx.ticker, ctx.as_of)
        ctx.tracker.record_tool("get_financials")
        ctx.tracker.record_tool("get_technical_indicators")
        ctx.tracker.record_tool("get_peers")

        metrics = ctx.metrics
        growth = metrics.growth.get("revenue_yoy")
        operating = metrics.value("Operating Margin")
        gross = metrics.value("Gross Margin")
        fcf = metrics.value("FCF Margin")
        pe = metrics.value("P/E")
        ps = metrics.value("P/S")
        debt = metrics.value("Debt / Equity")
        technical_score = ctx.technical.score

        def key_claim(name: str, text: str) -> None:
            metric = metrics.get(name)
            citations = [ctx.evidence.citation_from_metric(metric)] if metric else []
            if use_rag:
                query = f"{ctx.ticker} {name} {text}"
                chunks = retrieve(query, ctx.ticker, ctx.as_of, k=1, store=ctx.store)
                if chunks:
                    from rag.retrieval import citation_from_chunk

                    citations.append(citation_from_chunk(chunks[0]))
            ctx.add_claim(
                Claim(
                    text=text,
                    claim_type="numeric",
                    metric=metric.name if metric else None,
                    value=metric.value if metric else None,
                    unit=metric.unit if metric else None,
                    citations=citations,
                    confidence=0.75,
                )
            )

        if growth is not None:
            key_claim("Revenue Growth YoY", f"Revenue grew {fmt_pct(growth)} year over year.")
        if gross is not None:
            key_claim("Gross Margin", f"Gross margin was {fmt_pct(gross)}.")
        if operating is not None:
            key_claim("Operating Margin", f"Operating margin was {fmt_pct(operating)}.")
        if fcf is not None:
            key_claim("FCF Margin", f"Free-cash-flow margin was {fmt_pct(fcf)}.")
        if pe is not None:
            key_claim("P/E", f"The stock trades at {pe:.1f}x earnings.")
        if ps is not None:
            key_claim("P/S", f"The stock trades at {ps:.1f}x sales.")
        if debt is not None:
            key_claim("Debt / Equity", f"Debt to equity is {debt:.2f}x.")

        ctx.add_section("company_overview", "Company Overview", f"**{ctx.profile['name']} ({ctx.ticker})**\n\n{ctx.profile.get('description','')}", [])
        ctx.add_section(
            "fundamental",
            "Fundamental Analysis",
            f"Revenue growth is {fmt_pct(growth)}, gross margin is {fmt_pct(gross)} and operating margin is {fmt_pct(operating)}. "
            f"Free-cash-flow margin is {fmt_pct(fcf)} and debt/equity is {debt if debt is None else f'{debt:.2f}x'}.\n\n"
            + fundamental_section(ctx),
            [c for c in ctx.citations if c.doc_type in ("10-K", "10-Q")],
        )
        ctx.add_section("valuation", "Valuation", f"P/E is {pe:.1f}x and P/S is {ps:.1f}x." if pe and ps else "Valuation data is partially unavailable.", [])
        ctx.add_section("technical", "Technical Analysis", ctx.technical.summary, [])
        ctx.add_section("peer", "Peer Comparison", ctx.peers.narrative, [])
        events = extract_events(ctx.ticker, ctx.as_of, limit=6)
        for event in events:
            ctx.events.append(
                NewsEvent(
                    event=event["event"],
                    date=event["date"],
                    sentiment=event["sentiment"],
                    potential_impact=event["potential_impact"],
                    summary=event["summary"],
                    source=event["source"],
                    url=event.get("url"),
                )
            )
        ctx.add_section(
            "news",
            "Recent News & Events",
            "\n".join(f"- {e.date}: {e.event} (sentiment {e.sentiment:+.2f})" for e in ctx.events) or "No events available.",
            [],
        )

        risks = []
        if pe is not None and pe > 30:
            risks.append(RiskItem(category="Valuation Risk", risk="Multiple compression", severity=0.65, confidence=0.6, rationale=f"P/E is {pe:.1f}x."))
        risks.append(RiskItem(category="Business Risk", risk="Growth may decelerate", severity=0.55, confidence=0.6, rationale="Growth durability is uncertain."))
        risks.append(RiskItem(category="Competition Risk", risk="Competitive pressure", severity=0.55, confidence=0.5, rationale="Competition could pressure margins."))
        ctx.risks = risks
        ctx.add_section("risks", "Key Risks", "\n".join(f"- **{r.category}:** {r.risk} (severity {r.severity:.2f})" for r in risks), [])

        # A compact bull/bear pair keeps the baseline comparable but less developed.
        bull_points = [
            ThesisPoint(claim=f"Revenue growth is {fmt_pct(growth)}.", evidence=[], strength=0.55),
            ThesisPoint(claim=f"Operating margin is {fmt_pct(operating)}.", evidence=[], strength=0.5),
        ]
        bear_points = [
            ThesisPoint(claim=f"Valuation is {pe:.1f}x earnings." if pe else "Valuation is elevated.", evidence=[], strength=0.5),
            ThesisPoint(claim=f"Debt/equity is {debt:.2f}x." if debt else "Balance-sheet risk is uncertain.", evidence=[], strength=0.45),
        ]
        ctx.bull = Thesis(stance="bull", headline="Constructive view", summary="Growth and margins support the stock.", points=bull_points, confidence=0.55)
        ctx.bear = Thesis(stance="bear", headline="Cautious view", summary="Valuation and competition are risks.", points=bear_points, confidence=0.5)
        ctx.add_section("bull", "Bull Case", "\n".join(f"- {p.claim}" for p in bull_points), [])
        ctx.add_section("bear", "Bear Case", "\n".join(f"- {p.claim}" for p in bear_points), [])

        fund_score = 50 + clamp((growth or 0) * 160, -20, 20) + clamp(((operating or 0) - 0.15) * 80, -10, 15)
        val_score = assessments_score(ctx)
        risk_score = clamp(100 - sum(r.severity for r in risks) / len(risks) * 100, 0, 100)
        overall = 0.45 * fund_score + 0.25 * val_score + 0.15 * technical_score + 0.15 * risk_score
        rating = "Buy" if overall >= 65 else "Sell" if overall <= 40 else "Hold"
        confidence = 0.6 if use_rag else 0.5
        ctx.assess("Fundamental", "positive" if fund_score >= 62 else "negative" if fund_score <= 38 else "neutral", fund_score, 0.7, "Single-analyst fundamental score.")
        ctx.assess("Technical", "positive" if technical_score >= 62 else "negative" if technical_score <= 38 else "neutral", technical_score, 0.7, "Technical composite.")
        ctx.assess("Valuation", "positive" if val_score >= 62 else "negative" if val_score <= 38 else "neutral", val_score, 0.65, "Relative valuation score.")
        ctx.assess("Risk", "elevated" if risk_score < 45 else "moderate" if risk_score < 68 else "contained", risk_score, 0.6, "Average risk severity.")
        ctx.assess("News", "neutral", 50, 0.4, "Single-analyst baseline does not score news separately.")
        ctx.metadata.update({"rating": rating, "overall_score": round(overall, 2), "confidence": confidence, "baseline": "rag" if use_rag else "llm"})
        summary = (
            f"We rate {ctx.ticker} {rating}. Revenue growth is {fmt_pct(growth)}, operating margin is {fmt_pct(operating)}, "
            f"free-cash-flow margin is {fmt_pct(fcf)}, and the stock trades at {pe:.1f}x earnings."
            if pe is not None
            else f"We rate {ctx.ticker} {rating} based on the available metrics."
        )
        ctx.add_section("executive_summary", "Executive Summary", summary, [])
        ctx.add_section("evidence", "Evidence & Verification", "This baseline does not include a dedicated verification stage.", [])
        ctx.add_section("uncertainty", "Areas of Uncertainty", "- Single-analyst baseline; no debate, verification or independent judges in the generation loop.", [])
        ctx.add_section("confidence", "Confidence Estimates", f"Overall confidence: {confidence*100:.0f}%.", [])
        ctx.add_section("assumptions", "Important Assumptions", "- Recent growth and margins persist.", [])
        trace_output(trace, f"Baseline complete: rating={rating}, overall={overall:.1f}.", rag=use_rag)


def assessments_score(ctx: ResearchContext) -> float:
    if not ctx.peers:
        return 50.0
    ranks = ctx.peers.percentile_ranks
    ticker = ctx.ticker
    values = [ranks.get(field, {}).get(ticker) for field in ("revenue_growth", "gross_margin", "roic", "pe", "ps")]
    clean = [v for v in values if v is not None]
    return clamp(sum(clean) / len(clean) * 100, 0, 100) if clean else 50.0
