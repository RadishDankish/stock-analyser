"""Evidence graph construction and citation verification."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from core.schemas import Citation, Claim, Metric
from core.utils import extract_numbers, lexical_overlap, tokenize
from rag.retrieval import retrieve, retrieve_with_citations
from rag.store import VectorStore


class EvidenceBuilder:
    """Builds claims with links to either retrieved chunks or computed metrics."""

    def __init__(self, ticker: str, as_of: date, store: VectorStore | None = None):
        self.ticker = ticker.upper()
        self.as_of = as_of
        self.store = store or VectorStore()

    def computed_citation(
        self,
        label: str,
        value: float | None,
        unit: str = "",
        period: str | None = None,
        formula: str | None = None,
    ) -> Citation:
        formatted = f"{value:.4f}" if isinstance(value, float) else str(value)
        return Citation(
            source="Computed from financial statements",
            title=label,
            doc_type="computed",
            published_at=self.as_of,
            quote=f"{label} = {formatted} {unit}".strip()
            + (f" ({period})" if period else "")
            + (f" using {formula}" if formula else ""),
            source_quality=1.0,
            relevance=1.0,
            entailment=True,
            entailment_score=1.0,
        )

    def citation_from_metric(self, metric: Metric) -> Citation:
        return self.computed_citation(
            metric.name, metric.value, metric.unit, metric.period, metric.formula
        )

    def metric_claim(
        self,
        text: str,
        metric: Metric | None = None,
        *,
        claim_type: str = "numeric",
        confidence: float = 0.9,
        extra_citations: list[Citation] | None = None,
    ) -> Claim:
        citations = list(extra_citations or [])
        if metric is not None:
            citations.insert(0, self.citation_from_metric(metric))
        return Claim(
            text=text,
            claim_type=claim_type,  # type: ignore[arg-type]
            metric=metric.name if metric else None,
            value=metric.value if metric else None,
            unit=metric.unit if metric else None,
            period=metric.period if metric else None,
            citations=citations,
            confidence=confidence,
        )

    def retrieve_citation(self, query: str, doc_types: list[str] | None = None, k: int = 4) -> Citation | None:
        citations = retrieve_with_citations(query, self.ticker, self.as_of, k=k, doc_types=doc_types)
        return citations[0] if citations else None

    def textual_claim(
        self,
        text: str,
        claim_type: str = "factual",
        doc_types: list[str] | None = None,
        confidence: float = 0.7,
        extra_citations: list[Citation] | None = None,
    ) -> Claim:
        citations = list(extra_citations or [])
        if not citations:
            citation = self.retrieve_citation(text, doc_types=doc_types)
            if citation:
                citations.append(citation)
        return Claim(
            text=text,
            claim_type=claim_type,  # type: ignore[arg-type]
            citations=citations,
            confidence=confidence,
        )


def _number_matches(claim_value: float, evidence_numbers: list[float], claim_text: str, evidence: str) -> bool:
    """Compare a numeric claim with numbers in the evidence.

    Handles percent-vs-decimal representations and rounding.
    """
    if claim_value is None:
        return False
    candidates = list(evidence_numbers)
    if "%" in claim_text:
        candidates.extend([v / 100 for v in evidence_numbers])
        candidates.extend([v * 100 for v in evidence_numbers])
    for candidate in candidates:
        tolerance = max(abs(claim_value) * 0.02, 0.01)
        if abs(candidate - claim_value) <= tolerance:
            return True
    # Also allow normalized string comparison for currency formatting.
    formatted = f"{claim_value:,.2f}".rstrip("0").rstrip(".")
    return formatted in evidence or f"{claim_value:.1f}" in evidence


def _verify_computed(claim: Claim, citation: Citation, facts: dict[str, float | None]) -> float:
    if claim.value is None:
        return 0.8 if citation.quote else 0.0
    if claim.metric and claim.metric in facts:
        expected = facts[claim.metric]
        if expected is None:
            return 0.0
        tolerance = max(abs(expected) * 0.02, 0.01)
        return 1.0 if abs(claim.value - expected) <= tolerance else 0.0
    # Parse the value back from the citation quote.
    numbers = extract_numbers(citation.quote)
    if numbers and _number_matches(claim.value, numbers, claim.text, citation.quote):
        return 1.0
    return 0.75 if citation.quote else 0.0


def lexical_score(claim_text: str, claim_value: float | None, evidence: str, quote: str = "") -> float:
    """The original heuristic: 0.45 * token overlap + 0.35 numbers match + 0.20 quote present."""
    quote_norm = re.sub(r"\s+", " ", quote or "").strip().lower()
    evidence_norm = re.sub(r"\s+", " ", evidence).strip().lower()
    quote_present = bool(quote_norm) and quote_norm[:160] in evidence_norm
    overlap = lexical_overlap(claim_text, evidence)
    evidence_numbers = extract_numbers(evidence)
    numeric_ok = True
    if claim_value is not None:
        numeric_ok = _number_matches(claim_value, evidence_numbers, claim_text, evidence)
    numbers_in_claim = extract_numbers(claim_text)
    if numbers_in_claim and claim_value is None:
        numeric_ok = any(_number_matches(n, evidence_numbers, claim_text, evidence) for n in numbers_in_claim)
    score = 0.45 * overlap + (0.35 if numeric_ok else 0.0) + (0.20 if quote_present else 0.0)
    return min(1.0, score)


def _verify_chunk(claim: Claim, citation: Citation, store: VectorStore) -> float:
    chunk = store.get_chunk(citation.chunk_id) if citation.chunk_id else None
    if not chunk:
        # A citation that cannot be retrieved is not verifiable.
        return 0.0
    return lexical_score(claim.text, claim.value, chunk.get("text", ""), citation.quote or "")


_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def nli_numbers_ok(hypothesis: str, claim_value: float | None, evidence: str) -> tuple[bool, bool]:
    """(claim has numbers, all of them appear in the evidence). ISO dates are left to NLI."""
    evidence_numbers = extract_numbers(evidence)
    claim_numbers = extract_numbers(_ISO_DATE.sub(" ", hypothesis))
    if claim_value is not None:
        return True, _number_matches(claim_value, evidence_numbers, hypothesis, evidence)
    if claim_numbers:
        return True, all(_number_matches(n, evidence_numbers, hypothesis, evidence) for n in claim_numbers)
    return False, True


def nli_decision(
    claim_text: str,
    claim_value: float | None,
    evidence: str,
    published: str | None,
    scorer,
    threshold: float = 0.5,
) -> dict:
    """Pure NLI decision for one claim/evidence pair (used by the verifier and the evaluation).

    Returns entailment probability (capped at 0.3 if the claim's numbers are not in the
    evidence), the verdict label, whether it is supported, and the inputs used.
    """
    from rag.nli import build_premise, check, checkable_text

    premise = build_premise(evidence, published)
    hypothesis = checkable_text(claim_text)
    result = check(premise, hypothesis, scorer, published)
    score = result.entailment
    verdict = result.label
    has_numbers, numeric_ok = nli_numbers_ok(hypothesis, claim_value, evidence)
    if not numeric_ok:
        score = min(score, 0.3)
        if verdict == "entailment":
            verdict = "neutral"
    return {
        "score": score,
        "raw_entailment": result.entailment,
        "verdict": verdict,
        "supported": score >= threshold,
        "has_numbers": has_numbers,
        "premise": premise,
        "hypothesis": hypothesis,
    }


def resolve_method(method: str | None = None) -> tuple[str, str | None]:
    """Return ("nli", repo) or ("lexical", None) for the configured verification method.

    "auto" uses NLI only when the model is already in the local Hugging Face cache.
    An explicit "nli" without the model raises instead of silently falling back.
    """
    from core import hf
    from core.config import get_settings

    settings = get_settings().verification
    method = method or settings.method
    if method == "lexical":
        return "lexical", None
    available = hf.is_available(settings.nli_model)
    if method == "nli" and not available:
        raise RuntimeError(
            f"verification.method is 'nli' but {settings.nli_model} is not in the local Hugging Face "
            "cache (or torch/transformers are missing). Run: python scripts/fetch_models.py"
        )
    return ("nli", settings.nli_model) if available else ("lexical", None)


class CitationVerifier:
    """Citation checker: NLI over the cited chunk when the model is available, else lexical.

    Computed citations (metrics derived from statements) are always checked
    deterministically against the recomputed facts.
    """

    def __init__(
        self,
        store: VectorStore | None = None,
        threshold: float = 0.55,
        method: str | None = None,
        scorer=None,
    ):
        from core.config import get_settings

        self.store = store or VectorStore()
        self.threshold = threshold
        if scorer is not None:
            self.method, self.nli_model = "nli", "custom scorer"
        else:
            self.method, self.nli_model = resolve_method(method)
        settings = get_settings().verification
        self.nli_threshold = settings.nli_threshold
        self.second_opinion = settings.llm_second_opinion
        self.second_opinions = 0
        self._scorer = scorer
        if self.method == "nli" and scorer is None:
            from rag.nli import model_scorer

            self._scorer = model_scorer(self.nli_model)

    @property
    def method_label(self) -> str:
        return f"nli ({self.nli_model})" if self.method == "nli" else "lexical"

    def _nli_inputs(self, claim: Claim, citation: Citation) -> tuple[str, str, str | None, str] | None:
        """(premise, hypothesis, published, raw evidence) for a chunk citation, or None."""
        from rag.nli import build_premise, checkable_text

        chunk = self.store.get_chunk(citation.chunk_id) if citation.chunk_id else None
        if not chunk:
            return None
        published = chunk.get("published_at") or (
            citation.published_at.isoformat() if citation.published_at else None
        )
        evidence = chunk.get("text", "")
        return build_premise(evidence, published), checkable_text(claim.text), published, evidence

    def _prefetch_nli(self, claims: list[Claim]) -> None:
        """Score every (window, claim) pair in one batch so verify_claim hits the cache."""
        from rag.nli import windows

        premises: list[str] = []
        hypotheses: list[str] = []
        for claim in claims:
            for citation in claim.citations:
                if citation.doc_type == "computed":
                    continue
                inputs = self._nli_inputs(claim, citation)
                if not inputs:
                    continue
                premise, hypothesis, published, _ = inputs
                suffix = f"Published on {str(published)[:10]}." if published else ""
                for window in windows(premise, suffix=suffix):
                    premises.append(window)
                    hypotheses.append(hypothesis)
        if premises:
            self._scorer(premises, hypotheses)

    def _verify_chunk_nli(self, claim: Claim, citation: Citation) -> tuple[float, bool, str | None]:
        """Return (entailment probability, supported, verdict)."""
        inputs = self._nli_inputs(claim, citation)
        if not inputs:
            return 0.0, False, None
        _, _, published, evidence = inputs
        decision = nli_decision(claim.text, claim.value, evidence, published, self._scorer, self.nli_threshold)
        score, supported, verdict = decision["score"], decision["supported"], decision["verdict"]
        if self.second_opinion:
            from rag.second_opinion import ask, needs_second_opinion

            if needs_second_opinion(decision["raw_entailment"], decision["has_numbers"]):
                opinion = ask(decision["hypothesis"], decision["premise"])
                if opinion:
                    self.second_opinions += 1
                    citation.second_opinion = opinion["label"]
                    supported = opinion["label"] == "supported"
                    if opinion["label"] == "contradicted":
                        verdict = "contradiction"
        return score, supported, verdict

    def verify_claim(self, claim: Claim, facts: dict[str, float | None] | None = None) -> Claim:
        facts = facts or {}
        if not claim.citations:
            claim.verified = False
            claim.verification_note = "No supporting citation."
            return claim
        contradicted = False
        for citation in claim.citations:
            if citation.doc_type == "computed":
                score = _verify_computed(claim, citation, facts)
                supported = score >= self.threshold
            elif self.method == "nli":
                score, supported, citation.verdict = self._verify_chunk_nli(claim, citation)
                contradicted = contradicted or citation.verdict == "contradiction"
            else:
                score = _verify_chunk(claim, citation, self.store)
                supported = score >= self.threshold
            citation.entailment_score = round(score, 4)
            citation.entailment = supported
        claim.verified = any(c.entailment for c in claim.citations)
        if claim.verified:
            claim.verification_note = "Supported by cited evidence."
        elif contradicted:
            claim.verification_note = "Contradicted by cited evidence."
        else:
            claim.verification_note = "Citation does not sufficiently entail the claim."
        return claim

    def verify_claims(self, claims: list[Claim], facts: dict[str, float | None] | None = None) -> tuple[list[Claim], dict[str, Any]]:
        if self.method == "nli":
            self._prefetch_nli(claims)
        claims = [self.verify_claim(claim, facts) for claim in claims]
        all_citations = [c for claim in claims for c in claim.citations]
        supported_citations = [c for c in all_citations if c.entailment]
        claims_with_citation = [c for c in claims if c.citations]
        claims_with_support = [c for c in claims if c.verified]
        numeric_claims = [c for c in claims if c.claim_type == "numeric"]
        numeric_supported = [c for c in numeric_claims if c.verified]
        primary = [c for c in all_citations if c.source_quality >= 0.8]
        total_citations = max(len(all_citations), 1)
        total_claims = max(len(claims), 1)
        summary = {
            "claims": len(claims),
            "citations": len(all_citations),
            "citation_coverage": round(len(claims_with_citation) / total_claims, 4),
            "claim_support_rate": round(len(claims_with_support) / total_claims, 4),
            "citation_precision": round(len(supported_citations) / total_citations, 4),
            "citation_recall": round(
                sum(1 for c in claims_with_citation if c.verified) / total_claims, 4
            ),
            "entailment_rate": round(len(supported_citations) / total_citations, 4),
            "primary_source_usage": round(len(primary) / total_citations, 4),
            "numeric_accuracy": round(
                len(numeric_supported) / max(len(numeric_claims), 1), 4
            ),
            "unsupported_claims": [c.text for c in claims if not c.verified][:10],
            "verification_method": self.method_label,
            "contradicted_claims": sum(
                1 for c in claims if not c.verified and any(x.verdict == "contradiction" for x in c.citations)
            ),
            "second_opinions": self.second_opinions,
        }
        return claims, summary


def build_evidence_graph(claims: list[Claim]) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    seen: set[str] = set()
    for claim in claims:
        if claim.id not in seen:
            nodes.append({"id": claim.id, "type": "claim", "label": claim.text[:120], "verified": claim.verified})
            seen.add(claim.id)
        for citation in claim.citations:
            doc_key = f"doc:{citation.document_id or citation.title}"
            if doc_key not in seen:
                nodes.append(
                    {
                        "id": doc_key,
                        "type": "document",
                        "label": citation.title or citation.source,
                        "doc_type": citation.doc_type,
                        "source_quality": citation.source_quality,
                    }
                )
                seen.add(doc_key)
            if citation.chunk_id:
                chunk_key = f"chunk:{citation.chunk_id}"
                if chunk_key not in seen:
                    nodes.append(
                        {
                            "id": chunk_key,
                            "type": "chunk",
                            "label": (citation.quote or "")[:100],
                            "page": citation.page,
                        }
                    )
                    seen.add(chunk_key)
                edges.append({"source": claim.id, "target": doc_key, "type": "cites"})
                edges.append({"source": doc_key, "target": chunk_key, "type": "contains"})
            else:
                edges.append({"source": claim.id, "target": doc_key, "type": "cites"})
    return {"nodes": nodes, "edges": edges}


def metric_facts(metrics: list[Metric]) -> dict[str, float | None]:
    return {metric.name: metric.value for metric in metrics}
