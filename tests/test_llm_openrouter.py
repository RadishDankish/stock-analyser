"""The OpenRouter provider, against a fake HTTP server (httpx.MockTransport): no network, no key."""

from __future__ import annotations

import json
import uuid

import httpx

from core.config import LLMSettings, Settings
from core.llm import LLMClient


def _client(monkeypatch, handler):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    settings = Settings(llm=LLMSettings(provider="openrouter", model="vendor/test-model"))
    requests = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    return LLMClient(settings, transport=httpx.MockTransport(record)), requests


def _ok(content, model="vendor/test-model-2026-01", cost=0.00042):
    return httpx.Response(
        200,
        json={
            "model": model,
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 35, "cost": cost},
        },
    )


def test_offline_by_default(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    client = LLMClient(Settings())
    assert not client.live
    response = client.chat("system", "user")
    assert response.offline and response.text == "" and response.model == "offline"


def test_openrouter_without_key_stays_offline(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert not Settings(llm=LLMSettings(provider="openrouter")).llm_is_live


def test_chat_posts_openai_format_records_cost_and_caches(monkeypatch):
    client, requests = _client(monkeypatch, lambda request: _ok("A short bull case."))
    prompt = f"facts {uuid.uuid4()}"
    first = client.chat("You are an analyst.", prompt)
    assert first.text == "A short bull case." and not first.offline
    assert first.model == "vendor/test-model-2026-01"  # the model OpenRouter says answered
    assert first.input_tokens == 1200 and first.output_tokens == 35 and first.cost_usd == 0.00042
    request = requests[0]
    assert str(request.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer test-key-not-real"
    body = json.loads(request.content)
    assert body["model"] == "vendor/test-model" and body["usage"] == {"include": True}
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    second = client.chat("You are an analyst.", prompt)  # served from the disk cache
    assert second.cached and second.text == first.text and len(requests) == 1


def test_json_schema_becomes_response_format(monkeypatch):
    schema = {"type": "object", "properties": {"label": {"type": "string"}}, "required": ["label"]}
    client, requests = _client(monkeypatch, lambda request: _ok('{"label": "supported"}'))
    response = client.chat("Check.", f"claim {uuid.uuid4()}", json_schema=schema)
    assert json.loads(response.text) == {"label": "supported"}
    sent = json.loads(requests[0].content)["response_format"]
    assert sent["type"] == "json_schema" and sent["json_schema"]["schema"] == schema


def test_http_error_falls_back_to_offline(monkeypatch):
    client, _ = _client(monkeypatch, lambda request: httpx.Response(429, json={"error": {"message": "rate limited"}}))
    text, response = client.narrate("system", f"user {uuid.uuid4()}", fallback="deterministic text")
    assert text == "deterministic text"
    assert response.offline and "HTTP 429" in response.error
