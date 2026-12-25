"""Citation judge."""

from __future__ import annotations

from core.schemas import JudgeScore, ResearchReport
from core.utils import clamp
from agents.base import ResearchContext


def evaluate(ctx: ResearchContext, report: ResearchReport) -> JudgeScore:
    summary = ctx.verification_summary or {}
    precision = float(summary.get("citation_precision", 0.0))
    recall = float(summary.get("citation_recall", 0.0))
    entailment = float(summary.get("entailment_rate", 0.0))
    primary = float(summary.get("primary_source_usage", 0.0))
    coverage = float(summary.get("citation_coverage", 0.0))
    score = 100 * (0.30 * precision + 0.20 * recall + 0.30 * entailment + 0.10 * primary + 0.10 * coverage)
    citations = report.citations
    by_type: dict[str, int] = {}
    for citation in citations:
        by_type[citation.doc_type] = by_type.get(citation.doc_type, 0) + 1
    rationale = (
        f"{len(citations)} citations across {len(by_type)} source types; "
        f"precision {precision*100:.1f}%, recall {recall*100:.1f}%, entailment {entailment*100:.1f}%, "
        f"primary-source usage {primary*100:.1f}%; verifier: {summary.get('verification_method', 'lexical')}."
    )
    return JudgeScore(
        judge="citation",
        score=round(clamp(score, 0, 100), 2),
        rationale=rationale,
        details={
            "citations_by_type": by_type,
            "unsupported_examples": summary.get("unsupported_claims", [])[:8],
            "verification_method": summary.get("verification_method", "lexical"),
            "contradicted_claims": summary.get("contradicted_claims", 0),
        },
        metrics={
            "citation_precision": round(precision, 4),
            "citation_recall": round(recall, 4),
            "evidence_entailment": round(entailment, 4),
            "primary_source_usage": round(primary, 4),
            "citation_coverage": round(coverage, 4),
        },
    )
