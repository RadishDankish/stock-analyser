"""Local Hugging Face sequence classifiers (NLI and FinBERT), CPU, cache-only.

Models are loaded from the local Hugging Face cache only (``local_files_only=True``).
Nothing is downloaded at run time; fetch a model once with::

    python scripts/fetch_models.py

``torch`` and ``transformers`` are optional dependencies. When they or the model files
are missing, ``is_available`` returns False and callers fall back to the lexical
heuristics.
"""

from __future__ import annotations

import logging
import threading
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)
_LOCK = threading.Lock()
_MODELS: dict[str, tuple[Any, Any]] = {}


@lru_cache(maxsize=16)
def is_available(repo: str) -> bool:
    """True if torch/transformers are importable and the model is in the local cache."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        from huggingface_hub import try_to_load_from_cache
    except Exception:
        return False
    try:
        for filename in ("config.json", "model.safetensors"):
            found = try_to_load_from_cache(repo, filename)
            if not isinstance(found, str):
                return False
        return True
    except Exception:
        return False


def _load(repo: str) -> tuple[Any, Any]:
    with _LOCK:
        if repo not in _MODELS:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(repo, local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(repo, local_files_only=True)
            # Some checkpoints ship in fp16; fp32 is faster and exact on CPU.
            model = model.float().eval()
            _MODELS[repo] = (tokenizer, model)
            logger.info("Loaded %s", repo)
        return _MODELS[repo]


def tokenizer_for(repo: str) -> Any:
    return _load(repo)[0]


def classify(
    repo: str,
    texts: list[str],
    pairs: list[str] | None = None,
    *,
    max_length: int = 512,
    batch_size: int = 16,
) -> list[dict[str, float]]:
    """Return one ``{label: probability}`` dict per input (labels lower-cased)."""
    if not texts:
        return []
    import torch

    tokenizer, model = _load(repo)
    labels = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]) + (len(pairs[i]) if pairs else 0))
    texts = [texts[i] for i in order]
    pairs = [pairs[i] for i in order] if pairs is not None else None
    out: list[dict[str, float]] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            second = pairs[start : start + batch_size] if pairs is not None else None
            encoded = tokenizer(
                batch,
                second,
                return_tensors="pt",
                padding=True,
                truncation="only_first" if second is not None else True,
                max_length=max_length,
            )
            probs = model(**encoded).logits.float().softmax(-1).tolist()
            for row in probs:
                out.append({labels[i]: round(p, 6) for i, p in enumerate(row)})
    restored: list[dict[str, float]] = [{}] * len(out)
    for position, original in enumerate(order):
        restored[original] = out[position]
    return restored
