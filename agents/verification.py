"""Citation and fact verification agent."""

from __future__ import annotations

from collections import Counter

from rag.evidence import CitationVerifier, build_evidence_graph
from agents.base import ResearchContext, trace_output


def _facts(ctx: ResearchContext) -> dict[str, float | None]:
    facts: dict[str, float | None] = {}
    if ctx.metrics:
        for metric in ctx.metrics.metrics:
            facts[metric.name] = metric.value
    if ctx.technical:
        ind = ctx.technical.indicators
        facts.update(
            {
                "Price vs 200DMA": ind.get("price"),
                "SMA 20/50": ind.get("sma_20"),
                "RSI (14)": ind.get("rsi_14"),
                "MACD Histogram": ind.get("macd_hist"),
                "6M Momentum": ind.get("return_6m"),
                "Volatility (1Y)": ind.get("volatility_1y"),
                "Max Drawdown (1Y)": ind.get("max_drawdown_1y"),
                "Technical score": ctx.technical.score,
                "price": ind.get("price"),
            }
        )
    return facts


def audit(ctx: ResearchContext) -> dict:
    """Verify claims and return metrics without modifying report sections."""
    verifier = CitationVerifier(ctx.store)
    verified_claims, summary = verifier.verify_claims(ctx.claims, _facts(ctx))
    ctx.claims = verified_claims
    ctx.verification_summary = summary
    ctx.verification = summary
    ctx.metadata["evidence_graph"] = build_evidence_graph(verified_claims)
    return summary


def run(ctx: ResearchContext) -> dict:
    with ctx.tracker.trace("verification", f"Verify {len(ctx.claims)} claims") as trace:
        summary = audit(ctx)
        doc_counts = Counter(c.doc_type for claim in ctx.claims for c in claim.citations)
        doc_rows = "\n".join(f"| {doc_type} | {count} |" for doc_type, count in doc_counts.most_common())
        unsupported = summary.get("unsupported_claims", [])
        unsupported_md = (
            "\n".join(f"- {text}" for text in unsupported) if unsupported else "- None. Every claim has supporting evidence."
        )
        body = (
            "### Verification summary\n"
            f"| Metric | Value |\n|---|---:|\n"
            f"| Claims checked | {summary['claims']} |\n"
            f"| Citations | {summary['citations']} |\n"
            f"| Citation coverage | {summary['citation_coverage']*100:.1f}% |\n"
            f"| Citation precision | {summary['citation_precision']*100:.1f}% |\n"
            f"| Citation recall | {summary['citation_recall']*100:.1f}% |\n"
            f"| Evidence entailment | {summary['entailment_rate']*100:.1f}% |\n"
            f"| Primary-source usage | {summary['primary_source_usage']*100:.1f}% |\n"
            f"| Numeric claim accuracy | {summary['numeric_accuracy']*100:.1f}% |\n"
            f"| Claim support rate | {summary['claim_support_rate']*100:.1f}% |\n\n"
            f"### Citations by source type\n| Type | Count |\n|---|---:|\n{doc_rows or '| none | 0 |'}\n\n"
            f"### Unsupported or weakly supported claims\n{unsupported_md}\n\n"
            f"*Verification method: {summary.get('verification_method', 'lexical')}. Computed metrics are "
            "checked by deterministic numeric matching; cited text chunks are checked "
            + (
                "with an NLI model (claim vs. chunk plus its publication date), and numbers in the claim must "
                "also appear in the chunk. "
                if str(summary.get("verification_method", "")).startswith("nli")
                else "by lexical overlap, number matching and quote presence. "
            )
            + f"Contradicted claims: {summary.get('contradicted_claims', 0)}. "
            "The verifier's own accuracy is measured in evaluation/claim_labels (see README).*"
        )
        ctx.add_section(
            "evidence",
            "Evidence & Verification",
            body,
            [c for claim in ctx.claims for c in claim.citations],
        )
        ctx.tracker.record_retrieval(
            len([c for claim in ctx.claims for c in claim.citations if c.doc_type != "computed"]),
            sources=[c.source for claim in ctx.claims for c in claim.citations],
        )
        trace_output(
            trace,
            f"Verified {summary['claims']} claims; entailment={summary['entailment_rate']:.2f}, "
            f"numeric accuracy={summary['numeric_accuracy']:.2f}.",
            claims=summary["claims"],
            entailment=summary["entailment_rate"],
        )
        return summary
