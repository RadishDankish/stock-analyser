"""Fundamental analysis agent: deterministic metrics + grounded interpretation."""

from __future__ import annotations

from core.schemas import Financials, FundamentalMetrics
from core.utils import clamp, fmt_pct
from data import providers
from tools.financial_data import compute_fundamental_metrics
from agents.base import (
    ResearchContext,
    fundamental_section,
    metric_claim,
    stance_from_score,
    trace_output,
)


def _fundamental_score(metrics: FundamentalMetrics) -> float:
    growth = metrics.growth.get("revenue_yoy") or 0.0
    eps_growth = metrics.growth.get("eps_yoy") or 0.0
    gross = metrics.value("Gross Margin") or 0.0
    operating = metrics.value("Operating Margin") or 0.0
    fcf = metrics.value("FCF Margin") or 0.0
    roic = metrics.value("ROIC") or 0.0
    debt = metrics.value("Debt / Equity")
    score = 50.0
    score += clamp(growth * 180, -18, 22)
    score += clamp(eps_growth * 70, -10, 14)
    score += clamp((gross - 0.35) * 60, -10, 10)
    score += clamp((operating - 0.15) * 100, -10, 14)
    score += clamp((fcf - 0.08) * 120, -10, 12)
    score += clamp((roic - 0.10) * 120, -8, 14)
    if debt is not None:
        score -= clamp((debt - 0.6) * 18, 0, 12)
    return clamp(score, 0, 100)


def run(ctx: ResearchContext) -> FundamentalMetrics:
    with ctx.tracker.trace("fundamental", f"Compute fundamentals for {ctx.ticker}") as trace:
        financials: Financials = providers.get_financials(ctx.ticker, ctx.as_of)
        ctx.tracker.record_tool("get_financials")
        metrics = compute_fundamental_metrics(ctx.ticker, ctx.as_of, financials)
        ctx.financials = financials
        ctx.metrics = metrics

        score = _fundamental_score(metrics)
        stance = stance_from_score(score)
        available = sum(1 for m in metrics.metrics if m.value is not None)
        confidence = clamp(0.45 + available / len(metrics.metrics) * 0.45)
        if financials.source == "synthetic":
            confidence -= 0.03
        ctx.assess(
            "Fundamental",
            stance,
            score,
            confidence,
            f"Composite of growth, margins, cash generation, returns and leverage across {available} metrics.",
        )

        growth = metrics.growth
        period = metrics.period_end.isoformat() if metrics.period_end else "latest"
        revenue = metrics.value("Revenue (TTM)")
        rev_growth = growth.get("revenue_yoy")
        eps = metrics.value("EPS (TTM)")
        eps_growth = growth.get("eps_yoy")
        gross = metrics.value("Gross Margin")
        operating = metrics.value("Operating Margin")
        net_margin = metrics.value("Net Margin")
        fcf_margin = metrics.value("FCF Margin")
        fcf_yield = metrics.value("FCF Yield")
        roe = metrics.value("ROE")
        roic = metrics.value("ROIC")
        debt = metrics.value("Debt / Equity")
        current_ratio = metrics.value("Current Ratio")
        pe = metrics.value("P/E")
        ps = metrics.value("P/S")
        ev_ebitda = metrics.value("EV/EBITDA")
        revenue_cagr = growth.get("revenue_cagr_3y")

        if revenue is not None:
            direction = "increased" if (rev_growth or 0) >= 0 else "decreased"
            text = (
                f"TTM revenue for the period ended {period} was ${revenue/1e9:.2f} billion, "
                f"which {direction} {abs(rev_growth or 0)*100:.1f}% year over year."
            )
            metric_claim(ctx, "Revenue (TTM)", text)
            if rev_growth is not None:
                metric_claim(ctx, "Revenue Growth YoY", f"Revenue growth was {fmt_pct(rev_growth)} year over year on a TTM basis.")
        if revenue_cagr is not None:
            metric_claim(ctx, "Revenue CAGR 3Y", f"Three-year revenue CAGR was {fmt_pct(revenue_cagr)}.")
        if eps is not None:
            metric_claim(ctx, "EPS (TTM)", f"Diluted EPS on a TTM basis was ${eps:.2f}.")
        if eps_growth is not None:
            metric_claim(ctx, "EPS Growth YoY", f"EPS growth was {fmt_pct(eps_growth)} year over year.")
        if gross is not None:
            metric_claim(ctx, "Gross Margin", f"Gross margin was {fmt_pct(gross)}.")
        if operating is not None:
            metric_claim(ctx, "Operating Margin", f"Operating margin was {fmt_pct(operating)}.")
        if net_margin is not None:
            metric_claim(ctx, "Net Margin", f"Net margin was {fmt_pct(net_margin)}.")
        if fcf_margin is not None:
            metric_claim(ctx, "FCF Margin", f"Free-cash-flow margin was {fmt_pct(fcf_margin)}.")
        if roe is not None:
            metric_claim(ctx, "ROE", f"Return on equity was {fmt_pct(roe)}.")
        if roic is not None:
            metric_claim(ctx, "ROIC", f"Return on invested capital was {fmt_pct(roic)}.")
        if debt is not None:
            metric_claim(ctx, "Debt / Equity", f"Debt to equity was {debt:.2f}x.")
        if current_ratio is not None:
            metric_claim(ctx, "Current Ratio", f"The current ratio was {current_ratio:.2f}x.")
        if pe is not None:
            metric_claim(ctx, "P/E", f"The stock traded at {pe:.1f}x TTM earnings.")
        if ps is not None:
            metric_claim(ctx, "P/S", f"The stock traded at {ps:.1f}x TTM sales.")
        if ev_ebitda is not None:
            metric_claim(ctx, "EV/EBITDA", f"EV/EBITDA was {ev_ebitda:.1f}x.")
        if fcf_yield is not None:
            metric_claim(ctx, "FCF Yield", f"FCF yield was {fmt_pct(fcf_yield)}.")

        # Company overview with a primary-source citation where available.
        overview_citation = ctx.evidence.retrieve_citation(
            f"{ctx.profile.get('name','')} business overview products customers",
            doc_types=["10-K", "10-Q"],
            k=1,
        )
        overview_text = (
            f"{ctx.profile.get('name', ctx.ticker)} operates in the {ctx.profile.get('industry', 'unknown')} "
            f"industry within the {ctx.profile.get('sector', 'unknown')} sector. "
            f"{ctx.profile.get('description', '')} "
            f"At the analysis date the company reported TTM revenue of ${(revenue or 0)/1e9:.2f} billion "
            f"and a gross margin of {fmt_pct(gross)}."
        )
        overview_citations = [overview_citation] if overview_citation else []
        revenue_metric = metrics.get("Revenue (TTM)")
        if revenue_metric:
            overview_citations.append(ctx.evidence.citation_from_metric(revenue_metric))
        gross_metric = metrics.get("Gross Margin")
        if gross_metric:
            overview_citations.append(ctx.evidence.citation_from_metric(gross_metric))
        overview_claim = ctx.add_claim(
            ctx.evidence.textual_claim(
                overview_text,
                claim_type="factual",
                confidence=0.8,
                extra_citations=overview_citations,
            )
        )
        ctx.add_section(
            "company_overview",
            "Company Overview",
            f"**{ctx.profile.get('name', ctx.ticker)} ({ctx.ticker})** — {ctx.profile.get('sector', 'Unknown')} / "
            f"{ctx.profile.get('industry', 'Unknown')}\n\n{ctx.profile.get('description', '')}\n\n"
            f"Market capitalization is ${(metrics.market_cap or 0)/1e9:.1f} billion and the latest reported "
            f"period ended {period}.",
            overview_claim.citations,
        )

        valuation_text = (
            f"Valuation stands at {pe:.1f}x earnings and {ps:.1f}x sales."
            if pe is not None and ps is not None
            else "Valuation multiples are partially unavailable."
        )
        leverage_text = (
            f"Leverage of {debt:.2f}x debt/equity is a balance-sheet consideration. "
            if debt is not None and debt > 1.0
            else "Leverage remains moderate. "
        )
        interpretation = (
            f"The fundamental picture is {stance}. Revenue is "
            f"{'growing' if (rev_growth or 0) > 0 else 'contracting'} at {fmt_pct(rev_growth)}, "
            f"with a gross margin of {fmt_pct(gross)} and an operating margin of {fmt_pct(operating)}. "
            f"Free-cash-flow generation is {fmt_pct(fcf_margin)} of revenue and ROIC is {fmt_pct(roic)}. "
            + leverage_text
            + valuation_text
        )
        body = (
            f"{interpretation}\n\n"
            f"### Reported metrics\n{fundamental_section(ctx)}\n\n"
            f"*Data source: {financials.source}; {len(financials.periods)} quarterly periods available; "
            f"point-in-time cutoff {ctx.as_of}.*"
        )
        ctx.add_section("fundamental", "Fundamental Analysis", body, [c for c in ctx.citations if c.doc_type in ("10-K", "10-Q")][:2])
        ctx.add_section("valuation", "Valuation", _valuation_body(metrics), [])
        ctx.metadata["fundamental_source"] = financials.source
        ctx.metadata["periods_available"] = len(financials.periods)

        trace_output(
            trace,
            f"Computed {available} fundamental metrics; stance={stance}, score={score:.1f}.",
            source=financials.source,
            metrics=available,
        )
        return metrics


def _valuation_body(metrics: FundamentalMetrics) -> str:
    pe = metrics.value("P/E")
    ps = metrics.value("P/S")
    ev = metrics.value("EV/EBITDA")
    fcf_yield = metrics.value("FCF Yield")
    growth = metrics.growth.get("revenue_yoy")
    lines = [
        f"- **P/E (TTM):** {pe:.1f}x" if pe is not None else "- **P/E (TTM):** n/a",
        f"- **P/S (TTM):** {ps:.1f}x" if ps is not None else "- **P/S (TTM):** n/a",
        f"- **EV/EBITDA:** {ev:.1f}x" if ev is not None else "- **EV/EBITDA:** n/a",
        f"- **FCF yield:** {fmt_pct(fcf_yield)}" if fcf_yield is not None else "- **FCF yield:** n/a",
        f"- **Revenue growth:** {fmt_pct(growth)}" if growth is not None else "- **Revenue growth:** n/a",
    ]
    if pe is not None and growth is not None:
        peg = pe / (growth * 100) if growth > 0 else None
        if peg is not None:
            lines.append(f"- **P/E to growth (PEG):** {peg:.2f}x")
    lines.append(
        "\nValuation multiples are computed from point-in-time price and TTM financials; "
        "they are not adjusted for one-off items or share-based compensation."
    )
    return "\n".join(lines)
