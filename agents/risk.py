"""Risk agent: combines quantitative triggers with filing evidence."""

from __future__ import annotations

from typing import Any

from core.schemas import Citation, Claim, RiskItem
from core.utils import clamp, fmt_pct, parse_date, safe_div
from rag.retrieval import retrieve
from agents.base import ResearchContext, stance_from_score, trace_output


RISK_QUERIES = {
    "Competition": "competition competitors intense market share pricing",
    "Regulatory": "regulatory scrutiny compliance laws regulations",
    "Supply chain": "supply chain constraints components availability logistics",
    "Customer concentration": "customer concentration significant customers revenue",
    "Macroeconomic": "macroeconomic conditions interest rates inflation demand",
    "Execution": "capital investment execution integration capacity",
}


def _citation_from_query(ctx: ResearchContext, query: str, label: str) -> Citation | None:
    chunks = retrieve(query, ctx.ticker, ctx.as_of, k=1, doc_types=["10-K", "10-Q", "earnings"], store=ctx.store)
    if not chunks:
        return None
    chunk = chunks[0]
    return Citation(
        chunk_id=chunk["chunk_id"],
        document_id=chunk["document_id"],
        source=chunk.get("source", ""),
        title=f"{label}: {chunk.get('title', '')}",
        doc_type=chunk.get("doc_type", "10-K"),
        page=chunk.get("page"),
        section=chunk.get("section"),
        published_at=parse_date(chunk.get("published_at")),
        quote=chunk["text"][:420],
        source_quality=float(chunk.get("source_quality", 0.9)),
        relevance=float(chunk.get("score", 0.0)),
    )


def _margin_trend(ctx: ResearchContext) -> float | None:
    if not ctx.financials or len(ctx.financials.periods) < 8:
        return None
    periods = ctx.financials.as_of(ctx.as_of)
    if len(periods) < 8:
        return None
    latest = periods[-4:]
    prior = periods[-8:-4]
    latest_gm = safe_div(sum(p.gross_profit or 0 for p in latest), sum(p.revenue or 0 for p in latest))
    prior_gm = safe_div(sum(p.gross_profit or 0 for p in prior), sum(p.revenue or 0 for p in prior))
    if latest_gm is None or prior_gm is None:
        return None
    return latest_gm - prior_gm


def _peer_avg(ctx: ResearchContext, field: str) -> float | None:
    if not ctx.peers:
        return None
    values = [getattr(row, field) for row in ctx.peers.rows if not row.is_primary]
    clean = [v for v in values if v is not None]
    return sum(clean) / len(clean) if clean else None


def run(ctx: ResearchContext) -> list[RiskItem]:
    with ctx.tracker.trace("risk", f"Identify risks for {ctx.ticker}") as trace:
        risks: list[RiskItem] = []
        metrics = ctx.metrics
        rev_growth = metrics.growth.get("revenue_yoy") if metrics else None
        gross = metrics.value("Gross Margin") if metrics else None
        operating = metrics.value("Operating Margin") if metrics else None
        fcf_margin = metrics.value("FCF Margin") if metrics else None
        debt = metrics.value("Debt / Equity") if metrics else None
        current_ratio = metrics.value("Current Ratio") if metrics else None
        pe = metrics.value("P/E") if metrics else None
        ev_ebitda = metrics.value("EV/EBITDA") if metrics else None
        sector = (ctx.profile.get("sector") or "Unknown").lower()
        margin_trend = _margin_trend(ctx)
        peer_pe = _peer_avg(ctx, "pe")
        peer_ev = _peer_avg(ctx, "ev_ebitda")

        # 1. Valuation risk.
        severity = 0.3
        reasons = []
        if pe is not None:
            if peer_pe and pe > peer_pe * 1.25:
                severity += clamp((pe / peer_pe - 1) * 0.6, 0, 0.45)
                reasons.append(f"P/E of {pe:.1f}x is above the peer average of {peer_pe:.1f}x")
            elif pe > 40:
                severity += 0.2
                reasons.append(f"P/E of {pe:.1f}x is high in absolute terms")
        if ev_ebitda is not None and ev_ebitda > 25:
            severity += 0.15
            reasons.append(f"EV/EBITDA of {ev_ebitda:.1f}x is elevated")
        metrics_by_name = {m.name: m for m in (ctx.metrics.metrics if ctx.metrics else [])}

        def computed_evidence(*names: str) -> list[Citation]:
            citations = []
            for name in names:
                metric = metrics_by_name.get(name)
                if metric and metric.value is not None:
                    citations.append(ctx.evidence.citation_from_metric(metric))
            return citations

        if reasons or pe is not None:
            risks.append(
                RiskItem(
                    category="Valuation Risk",
                    risk="Multiple compression if growth expectations moderate",
                    severity=round(clamp(severity, 0.1, 0.9), 3),
                    confidence=0.75,
                    rationale="; ".join(reasons) or "Valuation is sensitive to changes in growth and discount rates.",
                    evidence=computed_evidence("P/E", "EV/EBITDA"),
                )
            )

        # 2. Financial / leverage risk.
        leverage_severity = 0.25
        if debt is not None:
            leverage_severity = clamp(0.2 + max(debt - 0.5, 0) * 0.35, 0.15, 0.9)
            if current_ratio is not None and current_ratio < 1.0:
                leverage_severity += 0.1
        risks.append(
            RiskItem(
                category="Financial Risk",
                risk="Balance-sheet leverage and liquidity",
                severity=round(clamp(leverage_severity, 0.1, 0.9), 3),
                confidence=0.85 if debt is not None else 0.5,
                rationale=(
                    f"Debt/equity is {debt:.2f}x and the current ratio is "
                    f"{current_ratio:.2f}x." if debt is not None and current_ratio is not None
                    else "Leverage and liquidity metrics are partially unavailable."
                ),
                evidence=computed_evidence("Debt / Equity", "Current Ratio"),
            )
        )

        # 3. Growth risk.
        growth_severity = 0.25
        if rev_growth is not None:
            growth_severity = clamp(0.25 + max(0.15 - rev_growth, 0) * 2.4, 0.1, 0.9)
        risks.append(
            RiskItem(
                category="Business Risk",
                risk="Revenue growth may decelerate",
                severity=round(growth_severity, 3),
                confidence=0.8 if rev_growth is not None else 0.5,
                rationale=f"TTM revenue growth was {fmt_pct(rev_growth)}; a slowdown would pressure the valuation.",
                evidence=computed_evidence("Revenue Growth YoY"),
            )
        )

        # 4. Margin risk.
        margin_severity = 0.25
        margin_reason = f"Gross margin is {fmt_pct(gross)} and operating margin is {fmt_pct(operating)}."
        if margin_trend is not None:
            margin_severity = clamp(0.3 + max(-margin_trend, 0) * 3, 0.1, 0.85)
            margin_reason += f" Gross margin changed {margin_trend*100:+.1f} percentage points versus the prior year."
        risks.append(
            RiskItem(
                category="Business Risk",
                risk="Margin compression from pricing, mix or input costs",
                severity=round(margin_severity, 3),
                confidence=0.75,
                rationale=margin_reason,
                evidence=computed_evidence("Gross Margin", "Operating Margin"),
            )
        )

        # 5. Execution / cash-generation risk.
        execution_severity = 0.3
        if fcf_margin is not None and fcf_margin < 0:
            execution_severity = 0.75
        elif fcf_margin is not None and fcf_margin < 0.05:
            execution_severity = 0.5
        risks.append(
            RiskItem(
                category="Execution Risk",
                risk="Investment and capacity expansion may not earn adequate returns",
                severity=round(execution_severity, 3),
                confidence=0.7,
                rationale=f"FCF margin is {fmt_pct(fcf_margin)}; capital intensity and execution determine future returns.",
                evidence=computed_evidence("FCF Margin"),
            )
        )

        # 6. Sector-specific geopolitical risk.
        if "technology" in sector or "semiconductor" in (ctx.profile.get("industry") or "").lower():
            geo_severity = 0.55
            geo_reason = "Semiconductor and technology supply chains are exposed to export controls and Taiwan/China concentration."
        elif "energy" in sector:
            geo_severity = 0.45
            geo_reason = "Commodity prices and geopolitics can move revenue and margins sharply."
        else:
            geo_severity = 0.3
            geo_reason = "International operations create exposure to geopolitics, tariffs and currency movements."
        risks.append(
            RiskItem(
                category="Geopolitical Risk",
                risk="Trade restrictions, tariffs or regional disruption",
                severity=geo_severity,
                confidence=0.55,
                rationale=geo_reason,
                evidence=[],
            )
        )

        # 7. Evidence-backed filing risks.
        for category, query in RISK_QUERIES.items():
            citation = _citation_from_query(ctx, query, category)
            severity = {
                "Competition": 0.58,
                "Regulatory": 0.52,
                "Supply chain": 0.5,
                "Customer concentration": 0.52,
                "Macroeconomic": 0.42,
                "Execution": 0.45,
            }[category]
            if category == "Competition" and (gross or 0) < 0.3:
                severity += 0.1
            if category == "Customer concentration":
                severity += 0.05 if (ctx.profile.get("sector") == "Technology") else 0
            risks.append(
                RiskItem(
                    category=(
                        "Competition Risk" if category == "Competition"
                        else "Regulatory Risk" if category == "Regulatory"
                        else "Supply Chain Risk" if category == "Supply chain"
                        else "Customer Concentration" if category == "Customer concentration"
                        else "Macroeconomic Risk" if category == "Macroeconomic"
                        else "Execution Risk"
                    ),
                    risk={
                        "Competition": "Competitive pressure on pricing, share and differentiation",
                        "Regulatory": "New or intensified regulation and compliance costs",
                        "Supply chain": "Component shortages, logistics disruption and cost inflation",
                        "Customer concentration": "A small number of customers account for a material share of revenue",
                        "Macroeconomic": "Slower demand or higher rates/input costs",
                        "Execution": "Operational execution on investments and integrations",
                    }[category],
                    severity=round(clamp(severity, 0.1, 0.9), 3),
                    confidence=round(0.55 + (citation.source_quality if citation else 0) * 0.25, 3),
                    rationale=(
                        "Identified in the company's filings: "
                        + (citation.quote[:260] if citation else "no filing excerpt retrieved")
                    ),
                    evidence=[citation] if citation else [],
                )
            )

        # Add risk claims with evidence. Keep the claim text short so the
        # entailment check compares the risk statement, not the severity metadata.
        for item in risks:
            ctx.add_claim(
                Claim(
                    text=f"{item.category}: {item.risk}.",
                    claim_type="risk",
                    citations=item.evidence,
                    confidence=item.confidence,
                )
            )
        ctx.risks = risks

        severity_avg = sum(r.severity for r in risks) / max(len(risks), 1)
        score = clamp(100 - severity_avg * 100, 0, 100)
        stance = "elevated" if score < 45 else "moderate" if score < 68 else "contained"
        confidence = clamp(0.45 + sum(1 for r in risks if r.evidence) / max(len(risks), 1) * 0.35)
        ctx.assess("Risk", stance, score, confidence, f"Average severity {severity_avg:.2f} across {len(risks)} risk categories.")

        rows = "\n".join(
            f"| {risk.category} | {risk.risk} | {risk.severity:.2f} | {risk.confidence:.2f} | "
            f"{'yes' if risk.evidence else 'no'} |"
            for risk in sorted(risks, key=lambda r: r.severity, reverse=True)
        )
        body = (
            f"The risk profile is **{stance}** (risk score {score:.0f}/100, where 100 is lowest risk). "
            f"The highest-severity items are listed first. Quantitative triggers are combined with "
            f"primary-source filing evidence where available.\n\n"
            f"| Category | Risk | Severity | Confidence | Evidence |\n|---|---|---:|---:|---|\n{rows}\n\n"
            "*Severity is a deterministic heuristic; it is not a probability of loss.*"
        )
        ctx.add_section("risks", "Key Risks", body, [c for r in risks for c in r.evidence][:10])
        ctx.tracker.record_tool("get_sec_filings", len(RISK_QUERIES))
        ctx.tracker.record_retrieval(
            sum(1 for r in risks if r.evidence), sources=[c.source for r in risks for c in r.evidence]
        )
        trace_output(trace, f"{len(risks)} risks; profile={stance}, score={score:.0f}.", risks=len(risks))
        return risks
