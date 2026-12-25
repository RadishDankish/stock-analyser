from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Must be set before importing application modules (settings are cached).
_TEST_DIR = Path(tempfile.mkdtemp(prefix="equity-tests-"))
os.environ.setdefault("EQUITY_DATA_SOURCE", "synthetic")
os.environ.setdefault("EQUITY_DB_PATH", str(_TEST_DIR / "test.db"))
os.environ.setdefault("EQUITY_LLM_PROVIDER", "offline")
# Tests must not pick up real checkpoints from data/models.
os.environ.setdefault("EQUITY_ML_MODEL_DIR", str(_TEST_DIR / "models"))
# Default tests use the lexical verifier/sentiment (fast, deterministic, no model needed).
# tests/test_nli.py covers the NLI path with a fake scorer and, if cached, the real model.
os.environ.setdefault("EQUITY_VERIFIER", "lexical")
os.environ.setdefault("EQUITY_SENTIMENT", "lexical")

import pytest


@pytest.fixture(scope="session")
def test_db() -> Path:
    from database.db import init_db

    path = _TEST_DIR / "test.db"
    init_db(path)
    return path
