"""Optional LLM second opinion for uncertain or numeric claims.

Off by default (``verification.llm_second_opinion``). It only runs when the LLM is enabled
(``llm.provider = "openrouter"`` plus ``OPENROUTER_API_KEY``) and only for citations where the
NLI result is uncertain (entailment probability inside ``second_opinion_band``) or the
claim contains numbers. The model is pinned (``second_opinion_model``) and every answer is
cached on disk by (model, claim, evidence), so reruns are free and reproducible.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from core.config import get_settings
from core.llm import LLMClient, extract_json

SYSTEM = (
    "You check whether a piece of evidence supports a claim. Use only the evidence text. "
    'Answer with JSON: {"label": "supported" | "not_supported" | "contradicted", "reason": "<one sentence>"}. '
    "Numbers must match the evidence (allow rounding); a claim that adds facts not in the evidence is not_supported."
)
LABELS = {"supported", "not_supported", "contradicted"}
SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": sorted(LABELS)},
        "reason": {"type": "string"},
    },
    "required": ["label", "reason"],
}


def cache_dir() -> Path:
    path = get_settings().cache_path / "second_opinion"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _key(model: str, claim: str, evidence: str) -> str:
    return hashlib.sha256(json.dumps([model, claim, evidence]).encode("utf-8")).hexdigest()[:32]


def needs_second_opinion(entailment: float, has_numbers: bool) -> bool:
    low, high = get_settings().verification.second_opinion_band
    return has_numbers or low <= entailment <= high


def ask(claim: str, evidence: str, client: LLMClient | None = None) -> dict[str, Any] | None:
    """Return {"label", "reason", "model", "cached"} or None if unavailable/unparseable."""
    settings = get_settings()
    model = settings.verification.second_opinion_model
    path = cache_dir() / f"{_key(model, claim, evidence)}.json"
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        return {**cached, "cached": True}
    client = client or LLMClient(settings)
    if not client.live:
        return None
    response = client.chat(
        SYSTEM,
        f"Evidence:\n{evidence[:6000]}\n\nClaim:\n{claim}",
        json_schema=SCHEMA,
        temperature=0.0,
        max_tokens=200,
        model=model,
    )
    if not response.text:
        return None
    try:
        parsed = extract_json(response.text)
        label = str(parsed.get("label", "")).strip().lower()
    except (ValueError, AttributeError):
        return None
    if label not in LABELS:
        return None
    result = {
        "label": label,
        "reason": str(parsed.get("reason", ""))[:300],
        "model": response.model,
        "requested_model": model,
    }
    path.write_text(json.dumps(result), encoding="utf-8")
    return {**result, "cached": False}
