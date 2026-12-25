"""NLI-based claim/evidence checking.

premise    = cited chunk text + "Published on <date>." (the citation's own metadata)
hypothesis = the claim's checkable text (system-added annotations removed, see below)

Long chunks are split into sentence windows; the window with the highest entailment
probability decides (SummaC-style "best supporting passage").
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from core import hf

# Annotations the agents add to evidence-based claims. They are computed by the system
# (sentiment scores, risk labels) and are not something a news chunk could entail, so
# they are removed before the NLI check. Numbers they carry are not checked here either.
_ANNOTATIONS = [
    re.compile(r"\s*was reported with (?:positive|negative|neutral) sentiment \([+-]?\d+(?:\.\d+)?\)", re.I),
    re.compile(r"\s*with sentiment [+-]?\d+(?:\.\d+)?", re.I),
    re.compile(r"\s*\((?:positive|negative|neutral), sentiment [+-]?\d+(?:\.\d+)?\)", re.I),
]
_LEADING_LABEL = re.compile(r"^(?:Catalyst|Negative event|Positive event|[A-Z][A-Za-z/&\- ]{2,40} Risk):\s*")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")

ENTAILMENT = "entailment"
CONTRADICTION = "contradiction"

# A scorer takes (premises, hypotheses) and returns {label: prob} per pair. The default
# uses the local HF model; tests pass a fake.
Scorer = Callable[[list[str], list[str]], list[dict[str, float]]]


@dataclass
class NLIResult:
    entailment: float
    neutral: float
    contradiction: float
    window: str

    @property
    def label(self) -> str:
        probs = {"entailment": self.entailment, "neutral": self.neutral, "contradiction": self.contradiction}
        return max(probs, key=probs.get)


def checkable_text(claim_text: str) -> str:
    """Strip system-added labels/annotations so only the evidence-based statement remains."""
    text = _LEADING_LABEL.sub("", claim_text.strip())
    for pattern in _ANNOTATIONS:
        text = pattern.sub("", text)
    return re.sub(r"\s{2,}", " ", text).strip()


def build_premise(chunk_text: str, published_at: str | None) -> str:
    text = re.sub(r"\s+", " ", chunk_text or "").strip()
    if published_at:
        text = f"{text} Published on {str(published_at)[:10]}."
    return text


def windows(premise: str, max_chars: int = 1400, suffix: str = "") -> list[str]:
    """Split a long premise into sentence windows of at most ~max_chars (~350 tokens)."""
    if len(premise) <= max_chars:
        return [premise]
    sentences = _SENTENCE_SPLIT.split(premise)
    out: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > max_chars:
            out.append(current)
            current = ""
        current = f"{current} {sentence}".strip()
    if current:
        out.append(current)
    # Keep the publication note in every window so dated claims can still be checked.
    return [w if not suffix or w.endswith(suffix) else f"{w} {suffix}" for w in out]


class CachingScorer:
    """Wraps a scorer with an in-memory and on-disk cache keyed by (model, premise, hypothesis).

    Calling it with many pairs at once scores only the uncached ones, in one batch.
    """

    def __init__(self, base: Scorer, model_key: str, disk: bool = True):
        self.base = base
        self.model_key = model_key
        self.memory: dict[tuple[str, str], dict[str, float]] = {}
        self.disk = None
        if disk:
            from data.cache import DiskCache

            self.disk = DiskCache("nli", ttl_hours=0)

    def _disk_key(self, premise: str, hypothesis: str) -> str:
        return f"{self.model_key}\x1f{premise}\x1f{hypothesis}"

    def __call__(self, premises: list[str], hypotheses: list[str]) -> list[dict[str, float]]:
        keys = list(zip(premises, hypotheses))
        missing = []
        for key in dict.fromkeys(keys):
            if key in self.memory:
                continue
            cached = self.disk.get(self._disk_key(*key)) if self.disk else None
            if cached is not None:
                self.memory[key] = cached
            else:
                missing.append(key)
        if missing:
            results = self.base([p for p, _ in missing], [h for _, h in missing])
            for key, result in zip(missing, results):
                self.memory[key] = result
                if self.disk:
                    self.disk.set(self._disk_key(*key), result)
        return [self.memory[key] for key in keys]


def model_scorer(repo: str) -> Scorer:
    def score(premises: list[str], hypotheses: list[str]) -> list[dict[str, float]]:
        return hf.classify(repo, premises, hypotheses)

    return CachingScorer(score, repo)


def check(
    premise: str,
    hypothesis: str,
    scorer: Scorer,
    published_at: str | None = None,
) -> NLIResult:
    suffix = f"Published on {str(published_at)[:10]}." if published_at else ""
    parts = windows(premise, suffix=suffix)
    probs = scorer(parts, [hypothesis] * len(parts))
    best = max(range(len(parts)), key=lambda i: probs[i].get(ENTAILMENT, 0.0))
    chosen = probs[best]
    # Contradiction is reported from the window that contradicts most strongly only if no
    # window supports the claim; otherwise the supporting window decides.
    if chosen.get(ENTAILMENT, 0.0) < 0.5:
        worst = max(range(len(parts)), key=lambda i: probs[i].get(CONTRADICTION, 0.0))
        if probs[worst].get(CONTRADICTION, 0.0) > chosen.get(CONTRADICTION, 0.0):
            best, chosen = worst, probs[worst]
    return NLIResult(
        entailment=float(chosen.get(ENTAILMENT, 0.0)),
        neutral=float(chosen.get("neutral", 0.0)),
        contradiction=float(chosen.get(CONTRADICTION, 0.0)),
        window=parts[best],
    )
