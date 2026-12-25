from datetime import date

import pytest

from agents.workflow import ResearchEngine


@pytest.fixture(scope="module")
def report():
    return ResearchEngine().run(
        "NVDA",
        date(2024, 6, 30),
        variant="full",
        persist=False,
        include_evaluation=False,
    )


def test_report_structure(report):
    assert report.ticker == "NVDA"
    assert report.rating in ("Buy", "Hold", "Sell")
    assert 0 <= report.confidence <= 1
    assert len(report.sections) >= 15
    keys = {section.key for section in report.sections}
    assert {"executive_summary", "fundamental", "technical", "peer", "bull", "bear", "risks", "evidence"} <= keys
    assert report.fundamentals is not None
    assert report.technical is not None
    assert report.peers is not None


def test_report_claims_and_citations(report):
    assert len(report.claims) >= 20
    assert len(report.citations) >= 10
    assert any(citation.doc_type == "computed" for citation in report.citations)
    assert any(citation.doc_type in ("10-K", "10-Q", "news", "earnings") for citation in report.citations)


def test_judges_run(report):
    assert len(report.judges.scores) == 5
    assert 0 <= report.judges.overall <= 100
    for score in report.judges.scores:
        assert 0 <= score.score <= 100
        assert score.judge in ("factuality", "citation", "reasoning", "completeness", "consistency")


def test_cost_tracking(report):
    assert report.cost.agents_executed >= 10
    assert report.cost.latency_ms > 0
    assert len(report.traces) >= 10


def test_future_date_rejected():
    with pytest.raises(ValueError):
        ResearchEngine().run("NVDA", date(2999, 1, 1), persist=False)


def test_unknown_variant_rejected():
    with pytest.raises(ValueError):
        ResearchEngine().run("NVDA", date(2024, 6, 30), variant="nope", persist=False)
