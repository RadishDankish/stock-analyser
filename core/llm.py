"""LLM access with a deterministic offline fallback.

The evaluation pipeline must be reproducible and runnable without an LLM. Every agent
therefore has a deterministic analytical implementation; when the LLM is enabled the agent
may ask it to *explain* the already-computed evidence in prose. If the model is unavailable,
the deterministic output is used and the trace records the fallback.

Provider: OpenRouter (https://openrouter.ai), an OpenAI-compatible HTTP API in front of many
models. The key is read from the environment variable named by ``llm.api_key_env``
(default ``OPENROUTER_API_KEY``). Token counts and the exact model that answered come from
the response; cost comes from OpenRouter's usage accounting (``usage.cost``, in USD).
Answers are cached on disk by (model, prompt, schema), so reruns are free and reproducible.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from core.config import Settings, get_settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


@dataclass
class LLMResponse:
    text: str
    model: str = "offline"
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    offline: bool = True
    error: str | None = None
    latency_ms: int = 0
    cached: bool = False

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class LLMUsage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    offline_fallbacks: int = 0
    errors: list[str] = field(default_factory=list)

    def add(self, response: LLMResponse) -> None:
        self.calls += 1
        self.input_tokens += response.input_tokens
        self.output_tokens += response.output_tokens
        self.cost_usd += response.cost_usd
        if response.offline:
            self.offline_fallbacks += 1
        if response.error:
            self.errors.append(response.error)


def estimate_tokens(text: str) -> int:
    """Cheap, dependency-free token estimate (~4 chars/token)."""
    return max(1, len(text) // 4)


def extract_json(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if match:
        return json.loads(match.group(1))
    raise ValueError("No JSON object found in model output")


class LLMClient:
    def __init__(
        self,
        settings: Settings | None = None,
        usage: LLMUsage | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        self.settings = settings or get_settings()
        self.config = self.settings.llm
        self.usage = usage or LLMUsage()
        self.transport = transport  # tests inject httpx.MockTransport

    @property
    def live(self) -> bool:
        return self.settings.llm_is_live

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self.settings.llm_api_key}",
            "Content-Type": "application/json",
            # Optional OpenRouter attribution headers; generic, no personal details.
            "X-Title": "equity-research-local",
        }
        with httpx.Client(timeout=self.config.timeout_seconds, transport=self.transport) as client:
            response = client.post(f"{self.config.base_url.rstrip('/')}/chat/completions", headers=headers, json=payload)
        if response.status_code >= 400:
            raise RuntimeError(f"OpenRouter HTTP {response.status_code}: {response.text[:300]}")
        body = response.json()
        if body.get("error"):
            raise RuntimeError(f"OpenRouter error: {str(body['error'])[:300]}")
        return body

    def chat(
        self,
        system: str,
        user: str,
        *,
        json_mode: bool = False,
        json_schema: dict | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> LLMResponse:
        model = model or self.config.model
        input_tokens = estimate_tokens(system) + estimate_tokens(user)
        if not self.live:
            return LLMResponse(
                text="",
                model="offline",
                input_tokens=input_tokens,
                output_tokens=0,
                cost_usd=0.0,
                offline=True,
            )
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user[: self.config.max_prompt_chars]}]
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.config.max_tokens,
            "usage": {"include": True},  # ask OpenRouter to report the cost of the call
        }
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": json_schema},
            }
        elif json_mode:
            payload["response_format"] = {"type": "json_object"}
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        from data.cache import DiskCache

        cache = DiskCache("llm", ttl_hours=0)
        cached = cache.get(key)
        if cached is not None:
            result = LLMResponse(**{**cached, "cached": True})
            self.usage.add(result)
            return result
        started = time.perf_counter()
        try:
            body = self._post(payload)
            text = (body["choices"][0]["message"].get("content") or "").strip()
            usage = body.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens", input_tokens))
            completion_tokens = int(usage.get("completion_tokens", estimate_tokens(text)))
            result = LLMResponse(
                text=text,
                # OpenRouter echoes the model that actually answered; record that.
                model=str(body.get("model") or model),
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                cost_usd=round(float(usage.get("cost") or 0.0), 8),
                offline=False,
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
            cache.set(key, {k: v for k, v in result.__dict__.items() if k != "cached"})
        except Exception as exc:  # network / provider errors -> deterministic fallback
            logger.warning("LLM call failed, using deterministic fallback: %s", exc)
            result = LLMResponse(
                text="",
                model=model,
                input_tokens=input_tokens,
                output_tokens=0,
                cost_usd=0.0,
                offline=True,
                error=str(exc)[:300],
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
        self.usage.add(result)
        return result

    def structured(
        self,
        system: str,
        user: str,
        schema: type[T],
        fallback: Callable[[], T],
    ) -> tuple[T, LLMResponse]:
        """Return a validated structured output, falling back deterministically."""
        response = self.chat(system, user, json_mode=True, json_schema=schema.model_json_schema())
        if not response.text:
            return fallback(), response
        try:
            parsed = extract_json(response.text)
            return schema.model_validate(parsed), response
        except (ValueError, ValidationError, TypeError) as exc:
            response.error = f"structured parse failed: {exc}"
            response.offline = True
            return fallback(), response

    def narrate(self, system: str, user: str, fallback: str) -> tuple[str, LLMResponse]:
        """Ask for a short prose answer, returning the fallback if offline."""
        response = self.chat(system, user)
        if not response.text:
            return fallback, response
        return response.text.strip(), response
