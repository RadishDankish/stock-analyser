"""Shared agent context and deterministic analyst helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from core.config import Settings, get_settings
from core.llm import LLMClient
from core.schemas import (
    AgentTrace,
    Claim,
    ConfidenceEstimate,
    Citation,
    DebateCritique,
    Financials,
    FundamentalMetrics,
    NewsEvent,
    PeerComparison,
    ReportSection,
    RiskItem,
    TechnicalSignals,
    Thesis,
)
from core.tracking import RunTracker
from core.utils import clamp, fmt_pct
from rag.evidence import EvidenceBuilder
from rag.store import VectorStore


@dataclass
class ResearchContext:
    ticker: str
    as_of: date
    tracker: RunTracker
    store: VectorStore | None = None
    llm: LLMClient | None = None
    settings: Settings | None = None
    profile: dict[str, Any] = field(default_factory=dict)
    financials: Financials | None = None
    metrics: FundamentalMetrics | None = None
    technical: TechnicalSignals | None = None
    peers: PeerComparison | None = None
    events: list[NewsEvent] = field(default_factory=list)
    news_summary: dict[str, Any] = field(default_factory=dict)
    risks: list[RiskItem] = field(default_factory=list)
    bull: Thesis | None = None
    bear: Thesis | None = None
    debate: DebateCritique | None = None
    claims: list[Claim] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    sections: dict[str, ReportSection] = field(default_factory=dict)
    confidence: list[ConfidenceEstimate] = field(default_factory=list)
    assessments: dict[str, dict[str, Any]] = field(default_factory=dict)
    verification: dict[str, Any] = field(default_factory=dict)
    verification_summary: dict[str, Any] = field(default_factory=dict)
    plan: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    section_order: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.settings = self.settings or get_settings()
        self.llm = self.llm or LLMClient(self.settings)
        self.store = self.store or VectorStore()
        self.evidence = EvidenceBuilder(self.ticker, self.as_of, self.store)

    # ------------------------------------------------------------- utilities
    def add_claim(self, claim: Claim) -> Claim:
        self.claims.append(claim)
        for citation in claim.citations:
            if citation.id not in {c.id for c in self.citations}:
                self.citations.append(citation)
        return claim

    def add_section(
        self,
        key: str,
        title: str,
        body: str,
        citations: list[Citation] | None = None,
    ) -> ReportSection:
        section = ReportSection(
            key=key,
            title=title,
            body=body.strip(),
            citations=citations or [],
        )
        if key not in self.sections:
            self.section_order.append(key)
        self.sections[key] = section
        return section

    def assess(
        self,
        area: str,
        stance: str,
        score: float,
        confidence: float,
        rationale: str,
    ) -> None:
        self.assessments[area] = {
            "area": area,
            "stance": stance,
            "score": round(clamp(score / 100.0) * 100.0, 2),
            "confidence": round(clamp(confidence), 3),
            "rationale": rationale,
        }
        self.confidence.append(
            ConfidenceEstimate(
                area=area,
                stance=stance,
                confidence=round(clamp(confidence), 3),
                rationale=rationale,
            )
        )


def trace_output(trace: AgentTrace | None, summary: str, **metadata: Any) -> None:
    if trace is None:
        return
    trace.output_summary = summary[:4000]
    trace.metadata.update(metadata)


def metric_value(ctx: ResearchContext, name: str) -> float | None:
    return ctx.metrics.value(name) if ctx.metrics else None


def metric_citation(ctx: ResearchContext, name: str) -> Citation | None:
    if not ctx.metrics:
        return None
    metric = ctx.metrics.get(name)
    return ctx.evidence.citation_from_metric(metric) if metric else None


def metric_claim(ctx: ResearchContext, name: str, text: str, confidence: float = 0.9) -> Claim:
    metric = ctx.metrics.get(name) if ctx.metrics else None
    return ctx.add_claim(
        ctx.evidence.metric_claim(text, metric, claim_type="numeric", confidence=confidence)
    )


def stance_from_score(score: float, bull: float = 62, bear: float = 38) -> str:
    return "positive" if score >= bull else "negative" if score <= bear else "neutral"


def fundamental_section(ctx: ResearchContext) -> str:
    if not ctx.metrics:
        return "Fundamental data was unavailable at the analysis date."
    metrics = ctx.metrics

    def val(name: str) -> str:
        metric = metrics.get(name)
        if not metric or metric.value is None:
            return "n/a"
        if metric.unit == "pct":
            return fmt_pct(metric.value)
        if metric.unit == "x":
            return f"{metric.value:.1f}x"
        if metric.unit == "usd" and metric.name in ("Market Cap", "Enterprise Value", "Revenue (TTM)"):
            value = metric.value
            return f"${value/1e9:.1f}B" if abs(value) >= 1e9 else f"${value/1e6:.1f}M"
        if metric.unit == "usd":
            return f"${metric.value:,.2f}"
        return f"{metric.value:.2f}"

    growth = metrics.growth
    lines = [
        f"**Revenue (TTM):** {val('Revenue (TTM)')}",
        f"**Revenue growth (YoY):** {fmt_pct(growth.get('revenue_yoy'))}",
        f"**Revenue CAGR (3Y):** {fmt_pct(growth.get('revenue_cagr_3y'))}",
        f"**EPS (TTM):** {val('EPS (TTM)')}",
        f"**EPS growth (YoY):** {fmt_pct(growth.get('eps_yoy'))}",
        f"**Gross margin:** {val('Gross Margin')}",
        f"**Operating margin:** {val('Operating Margin')}",
        f"**Net margin:** {val('Net Margin')}",
        f"**FCF margin:** {val('FCF Margin')}",
        f"**ROE:** {val('ROE')}",
        f"**ROIC:** {val('ROIC')}",
        f"**Debt / equity:** {val('Debt / Equity')}",
        f"**Current ratio:** {val('Current Ratio')}",
        f"**P/E:** {val('P/E')}",
        f"**P/S:** {val('P/S')}",
        f"**EV/EBITDA:** {val('EV/EBITDA')}",
        f"**FCF yield:** {val('FCF Yield')}",
    ]
    return "\n".join(f"- {line}" for line in lines)
