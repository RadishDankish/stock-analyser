"""Dependency-free deterministic embeddings.

A signed hashing embedder over word unigrams/bigrams and character trigrams.
It is not a replacement for a neural embedder, but it is deterministic, fast,
works offline and is sufficient for the evidence-retrieval benchmark.  The
``VectorStore`` interface accepts any object with ``embed``/``dim`` so a
sentence-transformer or hosted embedding model can be dropped in later.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Iterable

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9%.\-]*")


def _stable_hash(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "big")


class HashingEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim

    def _tokens(self, text: str) -> Iterable[tuple[str, float]]:
        words = TOKEN_RE.findall(text.lower())
        for word in words:
            yield word, 1.0
        for a, b in zip(words, words[1:]):
            yield f"{a}_{b}", 0.6
        joined = " ".join(words)
        for i in range(0, max(0, len(joined) - 2)):
            yield f"#{joined[i:i+3]}", 0.25

    def embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        if not text:
            return vector
        for token, weight in self._tokens(text):
            digest = _stable_hash(token)
            index = digest % self.dim
            sign = 1.0 if (digest >> 63) & 1 else -1.0
            vector[index] += sign * weight
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.embed(text) for text in texts])

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        if a.size == 0 or b.size == 0:
            return 0.0
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)


_default_embedder = HashingEmbedder()


def get_embedder() -> HashingEmbedder:
    return _default_embedder


def embedding_to_blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def blob_to_embedding(blob: bytes, dim: int) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()
