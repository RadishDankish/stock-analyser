"""Configuration loading.

Settings come from ``configs/default.json`` and can be overridden with
environment variables.  The defaults are deliberately offline-friendly: the
system must be reproducible without API keys or network access.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

try:  # optional, keeps .env usage convenient
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional
    pass

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "configs" / "default.json"


class DataSettings(BaseModel):
    source: Literal["auto", "synthetic", "live", "local"] = "auto"
    cache_dir: str = ".cache"
    download_dir: str = "data/downloads"
    cache_ttl_hours: int = 24
    default_lookback_days: int = 365 * 5
    request_timeout_seconds: int = 15
    max_peers: int = 5


class LLMSettings(BaseModel):
    """Optional prose from an OpenRouter model; offline/deterministic by default."""

    provider: Literal["offline", "openrouter"] = "offline"
    model: str = "google/gemma-4-31b-it:free"
    base_url: str = "https://openrouter.ai/api/v1"
    api_key_env: str = "OPENROUTER_API_KEY"
    temperature: float = 0.2
    max_tokens: int = 800
    timeout_seconds: int = 120
    max_prompt_chars: int = 20000
    enabled: bool = True


class JudgeSettings(BaseModel):
    factuality_weight: float = 0.30
    citation_weight: float = 0.25
    reasoning_weight: float = 0.20
    completeness_weight: float = 0.15
    consistency_weight: float = 0.10
    pass_threshold: float = 70.0


class VerificationSettings(BaseModel):
    """Claim verification (NLI), news sentiment and the optional LLM second opinion.

    "auto" uses a model only if its files are already in the local Hugging Face cache;
    nothing is downloaded at run time. Without the model the lexical heuristics are used.
    """

    method: Literal["auto", "nli", "lexical"] = "auto"
    nli_model: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    nli_threshold: float = 0.5
    sentiment_method: Literal["auto", "finbert", "lexical"] = "auto"
    sentiment_model: str = "ProsusAI/finbert"
    llm_second_opinion: bool = False
    second_opinion_model: str = "google/gemma-4-31b-it:free"
    second_opinion_band: tuple[float, float] = (0.2, 0.8)


class BenchmarkSettings(BaseModel):
    tickers: list[str] = Field(default_factory=lambda: ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"])
    dates: list[str] = Field(
        default_factory=lambda: ["2021-06-30", "2022-06-30", "2023-06-30", "2024-06-30"]
    )
    horizons_months: list[int] = Field(default_factory=lambda: [3, 6, 12])
    max_cases: int = 20


class MLSettings(BaseModel):
    """Walk-forward logistic/HGB model on CPU; placeholder when no checkpoint is safe for the date."""

    auto_train: bool = False
    model_type: str = "logistic"
    horizon: str = "3M"
    artifact_path: str | None = None
    model_dir: str = "data/models"
    notes: str = (
        "Placeholder model. Train explicitly with scripts/train_ml.py (or POST /api/ml/train), "
        "then point ml.artifact_path at the checkpoint."
    )


class Settings(BaseModel):
    app_name: str = "Autonomous Multi-Agent Equity Research"
    version: str = "1.0.0"
    database_path: str = "data/equity_research.db"
    research: dict[str, Any] = Field(
        default_factory=lambda: {
            "default_horizon_months": 12,
            "default_risk_free_rate": 0.045,
            "max_workers": 4,
            "max_llm_calls": 40,
            "news_lookback_days": 180,
        }
    )
    data: DataSettings = Field(default_factory=DataSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    judges: JudgeSettings = Field(default_factory=JudgeSettings)
    benchmark: BenchmarkSettings = Field(default_factory=BenchmarkSettings)
    ml: MLSettings = Field(default_factory=MLSettings)
    verification: VerificationSettings = Field(default_factory=VerificationSettings)
    peers: dict[str, list[str]] = Field(default_factory=dict)
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"])

    @property
    def db_file(self) -> Path:
        path = Path(self.database_path)
        if not path.is_absolute():
            path = ROOT_DIR / path
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def cache_path(self) -> Path:
        path = Path(self.data.cache_dir)
        if not path.is_absolute():
            path = ROOT_DIR / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def llm_api_key(self) -> str:
        return os.environ.get(self.llm.api_key_env, "").strip()

    @property
    def llm_is_live(self) -> bool:
        return self.llm.provider == "openrouter" and self.llm.enabled and bool(self.llm_api_key)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _env_overrides(payload: dict[str, Any]) -> dict[str, Any]:
    mapping = {
        "EQUITY_DB_PATH": ("database_path", str),
        "EQUITY_DATA_SOURCE": ("data", "source", str),
        "EQUITY_DOWNLOAD_DIR": ("data", "download_dir", str),
        "EQUITY_LLM_PROVIDER": ("llm", "provider", str),
        "EQUITY_LLM_MODEL": ("llm", "model", str),
        "EQUITY_LLM_BASE_URL": ("llm", "base_url", str),
        "EQUITY_LLM_ENABLED": ("llm", "enabled", lambda v: v.lower() in ("1", "true", "yes", "on")),
        "EQUITY_ML_AUTO_TRAIN": ("ml", "auto_train", lambda v: v.lower() in ("1", "true", "yes", "on")),
        "EQUITY_ML_ARTIFACT": ("ml", "artifact_path", str),
        "EQUITY_ML_MODEL_TYPE": ("ml", "model_type", str),
        "EQUITY_ML_HORIZON": ("ml", "horizon", str),
        "EQUITY_ML_MODEL_DIR": ("ml", "model_dir", str),
        "EQUITY_VERIFIER": ("verification", "method", str),
        "EQUITY_NLI_MODEL": ("verification", "nli_model", str),
        "EQUITY_SENTIMENT": ("verification", "sentiment_method", str),
        "EQUITY_SENTIMENT_MODEL": ("verification", "sentiment_model", str),
        "EQUITY_LLM_SECOND_OPINION": (
            "verification",
            "llm_second_opinion",
            lambda v: v.lower() in ("1", "true", "yes", "on"),
        ),
    }
    for env_name, keys in mapping.items():
        raw = os.environ.get(env_name)
        if raw is None or raw == "":
            continue
        target = payload
        for key in keys[:-2]:
            target = target.setdefault(key, {})
        target[keys[-2]] = keys[-1](raw)
    return payload


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    payload = _read_json(CONFIG_PATH)
    payload = _env_overrides(payload)
    return Settings.model_validate(payload)


def reload_settings() -> Settings:
    get_settings.cache_clear()
    return get_settings()
