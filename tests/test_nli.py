"""NLI verifier, FinBERT/lexical sentiment, LLM second opinion and judge-accuracy evaluation.

Most tests use a fake NLI scorer so they run without torch or model files. The last test
runs the real model only if it is already in the local Hugging Face cache.
"""

from __future__ import annotations

from datetime import date

import pytest

from core import hf
from core.config import get_settings
from core.schemas import Citation, Claim
from rag import evidence as evidence_module
from rag.evidence import CitationVerifier, lexical_score, nli_decision, resolve_method
from rag.nli import CachingScorer, build_premise, checkable_text, check, windows
from tools.sentiment import lexical_sentiment, score_texts


def fake_scorer(rules):
    """rules: list of (substring in hypothesis, substring in premise or None, label)."""
    calls = []

    def score(premises, hypotheses):
        out = []
        for premise, hypothesis in zip(premises, hypotheses):
            calls.append((premise, hypothesis))
            label = "neutral"
            for hyp_part, prem_part, rule_label in rules:
                if hyp_part in hypothesis and (prem_part is None or prem_part in premise):
                    label = rule_label
                    break
            probs = {"entailment": 0.05, "neutral": 0.05, "contradiction": 0.05}
            probs[label] = 0.9
            out.append(probs)
        return out

    score.calls = calls
    return score


class FakeStore:
    def __init__(self, chunks):
        self.chunks = chunks

    def get_chunk(self, chunk_id):
        return self.chunks.get(chunk_id)


def _claim(text, chunk_id="k1", value=None):
    return Claim(text=text, value=value, citations=[Citation(chunk_id=chunk_id, doc_type="news", quote="")])


def test_checkable_text_strips_system_annotations():
    assert checkable_text("Catalyst: Micron beat (2019-06-26) was reported with positive sentiment (+0.20).") == (
        "Micron beat (2019-06-26)."
    )
    assert checkable_text("Negative event: Probe opened (2020-01-02) with sentiment -0.54.") == "Probe opened (2020-01-02)."
    assert checkable_text("Competition Risk: Pricing pressure.") == "Pricing pressure."
    assert checkable_text("Revenue grew 12%.") == "Revenue grew 12%."


def test_windows_keep_publication_note():
    premise = build_premise(" ".join(f"Sentence number {i} is here." for i in range(200)), "2024-01-05")
    parts = windows(premise, suffix="Published on 2024-01-05.")
    assert len(parts) > 1
    assert all(part.endswith("Published on 2024-01-05.") for part in parts)
    assert all(len(part) <= 1500 for part in parts)


def test_check_uses_best_supporting_window():
    premise = " ".join(["Unrelated filler sentence."] * 120) + " Nvidia partners with Volvo."
    scorer = fake_scorer([("Volvo", "Volvo", "entailment")])
    result = check(premise, "Nvidia partners with Volvo.", scorer)
    assert result.label == "entailment" and result.entailment == 0.9


def test_verifier_nli_supports_and_flags_contradictions():
    store = FakeStore(
        {
            "k1": {"text": "Nvidia To Partner With Volvo On Self-Driving Trucks", "published_at": "2019-06-18"},
            "k2": {"text": "Apple reported quarterly results.", "published_at": "2023-10-12"},
        }
    )
    scorer = fake_scorer(
        [
            ("Volvo", "2019-06-18", "entailment"),
            ("2024-05-16", "2023-10-12", "contradiction"),
        ]
    )
    verifier = CitationVerifier(store, scorer=scorer)
    good = _claim("Nvidia To Partner With Volvo On Self-Driving Trucks was reported on 2019-06-18.")
    bad = _claim("Q1 2024 quarterly results was reported on 2024-05-16.", chunk_id="k2")
    claims, summary = verifier.verify_claims([good, bad])
    assert claims[0].verified is True
    assert claims[1].verified is False
    assert claims[1].verification_note == "Contradicted by cited evidence."
    assert claims[1].citations[0].verdict == "contradiction"
    assert summary["contradicted_claims"] == 1
    assert summary["verification_method"] == "nli (custom scorer)"
    # The lexical heuristic rejects the verbatim headline because the date counts as a number.
    assert lexical_score(good.text, None, store.chunks["k1"]["text"]) < 0.55


def test_nli_numbers_must_appear_in_evidence():
    scorer = fake_scorer([("price target", None, "entailment")])
    evidence = "Wedbush initiates NVIDIA at Outperform with a $184 price target."
    ok = nli_decision("Wedbush set a $184 price target.", None, evidence, "2019-06-27", scorer)
    wrong = nli_decision("Wedbush set a $148 price target.", None, evidence, "2019-06-27", scorer)
    assert ok["supported"] is True
    assert wrong["supported"] is False and wrong["score"] <= 0.3 and wrong["verdict"] == "neutral"


def test_caching_scorer_scores_each_pair_once():
    base = fake_scorer([])
    cached = CachingScorer(base, "fake", disk=False)
    cached(["p1", "p2"], ["h", "h"])
    cached(["p1", "p2", "p1"], ["h", "h", "h"])
    assert len(base.calls) == 2


def test_resolve_method(monkeypatch):
    assert resolve_method("lexical") == ("lexical", None)
    monkeypatch.setattr(hf, "is_available", lambda repo: False)
    assert resolve_method("auto") == ("lexical", None)
    with pytest.raises(RuntimeError, match="fetch_models"):
        resolve_method("nli")
    monkeypatch.setattr(hf, "is_available", lambda repo: True)
    assert resolve_method("auto")[0] == "nli"


def test_default_test_config_uses_lexical_verifier():
    # conftest pins the lexical path so the rest of the suite is model-independent.
    assert CitationVerifier(FakeStore({})).method == "lexical"


def test_sentiment_lexical_and_method_label():
    assert lexical_sentiment("Record profit and strong growth") > 0.3
    assert lexical_sentiment("Lawsuit and layoff after a miss") < -0.3
    scores, method = score_texts(["Analyst upgrade"], method="lexical")
    assert method == "lexical" and scores[0] == 0.2


def test_extract_events_keeps_synthetic_sentiment():
    from data import providers
    from tools.news import extract_events

    items = providers.get_news_items("AAPL", date(2024, 6, 28))
    raw = {(item["event"], item["date"]): item["sentiment"] for item in items}
    events = extract_events("AAPL", date(2024, 6, 28))
    assert events and all(e["sentiment_method"] == "synthetic fixture" for e in events)
    assert all(abs(e["sentiment"] - round(raw[(e["event"], e["date"])], 3)) < 1e-9 for e in events)


def test_second_opinion_is_cached_and_pinned(tmp_path, monkeypatch):
    from core.llm import LLMResponse
    from rag import second_opinion

    monkeypatch.setattr(second_opinion, "cache_dir", lambda: tmp_path)

    class FakeClient:
        live = True
        calls = []

        def chat(self, system, user, **kwargs):
            self.calls.append(kwargs["model"])
            return LLMResponse(text='{"label": "contradicted", "reason": "date differs"}', model="snap-2024", offline=False)

    client = FakeClient()
    first = second_opinion.ask("Claim", "Evidence", client=client)
    second = second_opinion.ask("Claim", "Evidence", client=client)
    assert first["label"] == "contradicted" and first["model"] == "snap-2024" and first["cached"] is False
    assert second["cached"] is True
    assert client.calls == [get_settings().verification.second_opinion_model]
    low, high = get_settings().verification.second_opinion_band
    assert second_opinion.needs_second_opinion((low + high) / 2, False)
    assert not second_opinion.needs_second_opinion(0.99, False)
    assert second_opinion.needs_second_opinion(0.99, True)


def test_second_opinion_skipped_without_llm(tmp_path, monkeypatch):
    from rag import second_opinion

    monkeypatch.setattr(second_opinion, "cache_dir", lambda: tmp_path)
    assert second_opinion.ask("Claim", "Evidence") is None  # offline in tests


def test_labeled_sample_and_lexical_evaluation():
    from evaluation.judge_accuracy import LABEL_DIR, evaluate_claims, load_jsonl

    rows = load_jsonl(LABEL_DIR / "claims.jsonl")
    assert len(rows) >= 250
    assert {r["label"] for r in rows} == {"supported", "not_supported"}
    assert {r["label_source"] for r in rows} <= {"human", "claude-draft", "construction"}
    result = evaluate_claims(rows, "lexical")
    assert result["overall"]["n"] == len(rows)
    assert 0 <= result["overall"]["accuracy"] <= 1


def test_evaluation_with_fake_nli_scorer():
    from evaluation.judge_accuracy import evaluate_claims

    rows = [
        {"claim": "A happened.", "evidence": "A happened.", "published": None, "label": "supported", "origin": "t"},
        {"claim": "B happened.", "evidence": "A happened.", "published": None, "label": "not_supported", "origin": "t"},
    ]
    scorer = fake_scorer([("A happened", "A happened", "entailment")])
    result = evaluate_claims(rows, "nli", scorer=scorer)
    assert result["overall"]["accuracy"] == 1.0


def test_news_events_cite_their_own_article():
    from agents.workflow import run_research

    report = run_research("AAPL", "2024-06-28", persist=False)
    dated = [e for e in report.events if e.citations and e.citations[0].published_at]
    assert dated
    assert all(e.citations[0].published_at == e.date for e in dated)


@pytest.mark.skipif(
    not hf.is_available(get_settings().verification.nli_model), reason="NLI model not in local HF cache"
)
def test_real_nli_model_on_known_pairs():
    from rag.nli import model_scorer

    scorer = model_scorer(get_settings().verification.nli_model)
    supported = nli_decision(
        "Nvidia To Partner With Volvo On Self-Driving Trucks was reported on 2019-06-18.",
        None,
        "Nvidia To Partner With Volvo On Self-Driving Trucks",
        "2019-06-18",
        scorer,
    )
    wrong_date = nli_decision(
        "Apple reported quarterly results was reported on 2024-05-16.",
        None,
        "Apple Inc. (AAPL) reported quarterly results.",
        "2023-10-12",
        scorer,
    )
    assert supported["supported"] and supported["verdict"] == "entailment"
    assert not wrong_date["supported"] and wrong_date["verdict"] == "contradiction"
