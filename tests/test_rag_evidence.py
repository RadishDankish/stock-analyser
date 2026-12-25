from datetime import date

from core.schemas import Citation, Claim
from rag.evidence import CitationVerifier, EvidenceBuilder, build_evidence_graph
from rag.ingestion import ingest_ticker
from rag.retrieval import retrieve
from rag.store import VectorStore


def test_ingestion_and_retrieval():
    store = VectorStore()
    stats = ingest_ticker("NVDA", date(2024, 6, 30), store=store, force=True)
    assert stats["documents"] > 0
    assert stats["chunks"] > 0
    chunks = retrieve("revenue growth data center", "NVDA", date(2024, 6, 30), k=5, store=store)
    assert chunks
    assert all(c["published_at"] <= "2024-06-30" for c in chunks)
    assert chunks[0]["score"] > 0


def test_retrieval_respects_as_of():
    store = VectorStore()
    ingest_ticker("AAPL", date(2022, 6, 30), store=store, force=True)
    chunks = store.search("revenue", "AAPL", date(2022, 6, 30), k=20)
    assert chunks
    assert all(c["published_at"] <= "2022-06-30" for c in chunks)


def test_computed_claim_verification():
    builder = EvidenceBuilder("NVDA", date(2024, 6, 30))
    metric = builder.computed_citation("Gross Margin", 0.75, "pct")
    claim = Claim(
        text="Gross margin was 75%.",
        claim_type="numeric",
        metric="Gross Margin",
        value=0.75,
        citations=[metric],
    )
    verifier = CitationVerifier()
    verified, summary = verifier.verify_claims([claim], {"Gross Margin": 0.75})
    assert verified[0].verified is True
    assert summary["numeric_accuracy"] == 1.0


def test_false_numeric_claim_is_rejected():
    citation = Citation(
        source="filings",
        title="10-K",
        doc_type="10-K",
        chunk_id="nonexistent",
        quote="Revenue was 10 million.",
        source_quality=1.0,
    )
    claim = Claim(
        text="Revenue was 999 million.",
        claim_type="numeric",
        value=999_000_000,
        citations=[citation],
    )
    verifier = CitationVerifier()
    verified, _ = verifier.verify_claims([claim], {})
    assert verified[0].verified is False


def test_evidence_graph():
    from core.schemas import Metric

    builder = EvidenceBuilder("NVDA", date(2024, 6, 30))
    metric = Metric(name="Revenue", value=1.0, unit="usd")
    claim = builder.metric_claim("Revenue grew.", metric)
    graph = build_evidence_graph([claim])
    assert any(node["type"] == "claim" for node in graph["nodes"])
    assert graph["edges"]
