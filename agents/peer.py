"""Peer identification and relative valuation agent."""

from __future__ import annotations

from core.schemas import Claim, PeerComparison
from core.utils import clamp, fmt_pct
from tools.financial_data import get_peer_comparison
from agents.base import ResearchContext, stance_from_score, trace_output


def _fmt(value: float | None, unit: str) -> str:
    if value is None:
        return "n/a"
    if unit == "pct":
        return fmt_pct(value)
    if unit == "x":
        return f"{value:.1f}x"
    if unit == "usd":
        if abs(value) >= 1e9:
            return f"${value/1e9:.1f}B"
        return f"${value/1e6:.1f}M"
    return f"{value:.2f}"


def _peer_score(comparison: PeerComparison) -> float:
    ranks = comparison.percentile_ranks
    primary = comparison.ticker
    components: list[float] = []
    for field in ("revenue_growth", "gross_margin", "operating_margin", "fcf_margin", "roic"):
        value = ranks.get(field, {}).get(primary)
        if value is not None:
            components.append(value * 100)
    for field in ("pe", "ps", "ev_ebitda"):
        value = ranks.get(field, {}).get(primary)
        if value is not None:
            components.append(value * 100)
    if not components:
        return 50.0
    return clamp(sum(components) / len(components), 0, 100)


def run(ctx: ResearchContext) -> PeerComparison:
    with ctx.tracker.trace("peer", f"Peer comparison for {ctx.ticker}") as trace:
        comparison = get_peer_comparison(ctx.ticker, ctx.as_of)
        ctx.peers = comparison
        ctx.tracker.record_tool("get_peers")
        primary = next((r for r in comparison.rows if r.is_primary), comparison.rows[0] if comparison.rows else None)
        peer_rows = [r for r in comparison.rows if not r.is_primary]
        peer_avg_growth = _avg([r.revenue_growth for r in peer_rows])
        peer_avg_gross = _avg([r.gross_margin for r in peer_rows])
        peer_avg_pe = _avg([r.pe for r in peer_rows])
        peer_avg_ps = _avg([r.ps for r in peer_rows])
        peer_avg_ev = _avg([r.ev_ebitda for r in peer_rows])
        peer_avg_roic = _avg([r.roic for r in peer_rows])

        if primary:
            if primary.revenue_growth is not None and peer_avg_growth is not None:
                gap = primary.revenue_growth - peer_avg_growth
                citation = ctx.evidence.computed_citation(
                    "Revenue growth vs peers", primary.revenue_growth, "pct", ctx.as_of.isoformat()
                )
                ctx.add_claim(
                    ctx.evidence.metric_claim(
                        f"Revenue growth of {fmt_pct(primary.revenue_growth)} is "
                        f"{'above' if gap >= 0 else 'below'} the peer average of {fmt_pct(peer_avg_growth)}.",
                        metric=None,
                        extra_citations=[citation],
                    )
                )
            if primary.gross_margin is not None and peer_avg_gross is not None:
                gap = primary.gross_margin - peer_avg_gross
                citation = ctx.evidence.computed_citation(
                    "Gross margin vs peers", primary.gross_margin, "pct", ctx.as_of.isoformat()
                )
                ctx.add_claim(
                    Claim(
                        text=(
                            f"Gross margin of {fmt_pct(primary.gross_margin)} is "
                            f"{'above' if gap >= 0 else 'below'} the peer average of {fmt_pct(peer_avg_gross)}."
                        ),
                        claim_type="numeric",
                        citations=[citation],
                        confidence=0.8,
                    )
                )
            if primary.pe is not None and peer_avg_pe is not None:
                premium = primary.pe / peer_avg_pe - 1 if peer_avg_pe else 0
                relation = "premium" if premium >= 0 else "discount"
                citation = ctx.evidence.computed_citation("P/E vs peers", primary.pe, "x", ctx.as_of.isoformat())
                ctx.add_claim(
                    ctx.evidence.metric_claim(
                        f"The P/E multiple of {primary.pe:.1f}x represents a {abs(premium)*100:.1f}% "
                        f"{relation} to the peer average of {peer_avg_pe:.1f}x.",
                        metric=None,
                        extra_citations=[citation],
                    )
                )
            if primary.roic is not None and peer_avg_roic is not None:
                citation = ctx.evidence.computed_citation("ROIC vs peers", primary.roic, "pct", ctx.as_of.isoformat())
                ctx.add_claim(
                    ctx.evidence.metric_claim(
                        f"ROIC of {fmt_pct(primary.roic)} compares with a peer average of {fmt_pct(peer_avg_roic)}.",
                        metric=None,
                        extra_citations=[citation],
                    )
                )

        score = _peer_score(comparison)
        stance = stance_from_score(score)
        confidence = clamp(0.4 + min(len(comparison.rows), 6) / 6 * 0.45)
        ctx.assess(
            "Valuation",
            stance,
            score,
            confidence,
            f"Relative growth/margin/return and multiple percentile score across {len(comparison.rows)} companies.",
        )

        header = "| Metric | " + " | ".join(r.ticker for r in comparison.rows) + " |"
        separator = "|---|" + "---:|" * len(comparison.rows)
        metric_rows = [
            ("Market cap", "usd"),
            ("Revenue growth", "pct"),
            ("EPS growth", "pct"),
            ("Gross margin", "pct"),
            ("Operating margin", "pct"),
            ("FCF margin", "pct"),
            ("ROIC", "pct"),
            ("P/E", "x"),
            ("P/S", "x"),
            ("EV/EBITDA", "x"),
            ("Debt/equity", "x"),
        ]
        lines = [header, separator]
        for label, unit in metric_rows:
            field = {
                "Market cap": "market_cap",
                "Revenue growth": "revenue_growth",
                "EPS growth": "eps_growth",
                "Gross margin": "gross_margin",
                "Operating margin": "operating_margin",
                "FCF margin": "fcf_margin",
                "ROIC": "roic",
                "P/E": "pe",
                "P/S": "ps",
                "EV/EBITDA": "ev_ebitda",
                "Debt/equity": "debt_equity",
            }[label]
            values = [_fmt(getattr(r, field), unit) for r in comparison.rows]
            lines.append(f"| {label} | " + " | ".join(values) + " |")
        table = "\n".join(lines)
        relative_text = (
            f"{comparison.narrative} "
            f"Peer averages: revenue growth {fmt_pct(peer_avg_growth)}, gross margin {fmt_pct(peer_avg_gross)}, "
            f"P/E {_fmt(peer_avg_pe, 'x')}, P/S {_fmt(peer_avg_ps, 'x')}, EV/EBITDA {_fmt(peer_avg_ev, 'x')}."
        )
        ctx.add_section("peer", "Peer Comparison", f"{relative_text}\n\n{table}", [])
        ctx.add_section(
            "valuation",
            "Valuation",
            f"{relative_text}\n\n### Relative valuation\n{table}",
            [],
        )
        trace_output(
            trace,
            f"Compared {len(comparison.rows)} companies; valuation stance={stance}, score={score:.1f}.",
            peers=comparison.peers,
        )
        return comparison


def _avg(values: list[float | None]) -> float | None:
    clean = [v for v in values if v is not None]
    return sum(clean) / len(clean) if clean else None
