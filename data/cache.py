"""Tiny disk cache used by data providers and RAG ingestion."""

from __future__ import annotations

import hashlib
import pickle
import time
from pathlib import Path
from typing import Any

from core.config import get_settings


class DiskCache:
    def __init__(self, namespace: str = "default", ttl_hours: float | None = None):
        self.root = get_settings().cache_path / namespace
        self.root.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = (ttl_hours if ttl_hours is not None else get_settings().data.cache_ttl_hours) * 3600

    def _path(self, key: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        return self.root / f"{digest}.pkl"

    def get(self, key: str) -> Any | None:
        path = self._path(key)
        if not path.exists():
            return None
        if self.ttl_seconds > 0 and (time.time() - path.stat().st_mtime) > self.ttl_seconds:
            return None
        try:
            with path.open("rb") as handle:
                return pickle.load(handle)
        except Exception:
            return None

    def set(self, key: str, value: Any) -> None:
        path = self._path(key)
        try:
            with path.open("wb") as handle:
                pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            # Caching must never break the analysis pipeline.
            pass

    def clear(self) -> None:
        for file in self.root.glob("*.pkl"):
            try:
                file.unlink()
            except OSError:
                pass
