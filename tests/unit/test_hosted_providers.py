"""Unit tests for hosted LLM provider adapters, retry backoff, and cost tracking."""

from __future__ import annotations

import json

import httpx
import pytest
from app.config.settings import ModelConfig
from app.providers.base import Completion, Message
from app.providers.client import LLMClient
from app.providers.factory import build_embedding_provider, build_provider
from app.providers.hosted import (
    AnthropicProvider,
    GeminiProvider,
    OpenAICompatibleProvider,
)
from app.providers.usage import UsageTracker, active_usage_scope, estimate_cost_usd


def test_openai_compatible_complete_and_embed() -> None:
    seen: list[tuple[str, dict[str, str], dict[str, object]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append((str(request.url), dict(request.headers), body))
        if str(request.url).endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={
                    "model": "gpt-4o",
                    "choices": [{"message": {"role": "assistant", "content": "fixed"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50},
                },
            )
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 0, "embedding": [0.1, 0.2]},
                    {"index": 1, "embedding": [0.3, 0.4]},
                ]
            },
        )

    provider = OpenAICompatibleProvider(
        endpoint="https://api.openai.test/v1",
        api_key="sk-test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep_fn=lambda _: None,
    )
    comp = provider.complete(
        [Message(role="system", content="sys"), Message(role="user", content="hi")],
        model="gpt-4o",
        temperature=0.1,
        max_tokens=256,
    )
    assert comp.text == "fixed"
    assert comp.model == "gpt-4o"
    assert comp.prompt_tokens == 100
    assert comp.completion_tokens == 50
    assert comp.latency_ms is not None and comp.latency_ms >= 0
    assert seen[0][1]["authorization"] == "Bearer sk-test"

    vecs = provider.embed(["a", "b"], model="text-embedding-3-small")
    assert vecs == [[0.1, 0.2], [0.3, 0.4]]


def test_gemini_provider_uses_header_auth_and_maps_usage() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "gemini-patch"}]}}],
                "usageMetadata": {"promptTokenCount": 200, "candidatesTokenCount": 40},
            },
        )

    provider = GeminiProvider(
        endpoint="https://generativelanguage.googleapis.test/v1beta",
        api_key="gem-secret",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep_fn=lambda _: None,
    )
    comp = provider.complete(
        [
            Message(role="system", content="be concise"),
            Message(role="user", content="bug"),
            Message(role="assistant", content="ack"),
            Message(role="user", content="fix"),
        ],
        model="gemini-2.5-pro",
        temperature=0.2,
        max_tokens=512,
    )
    assert comp.text == "gemini-patch"
    assert comp.prompt_tokens == 200
    assert comp.completion_tokens == 40
    # API key must stay in header, never in URL query string.
    assert "gem-secret" not in str(seen["url"])
    headers = seen["headers"]
    assert isinstance(headers, dict) and headers["x-goog-api-key"] == "gem-secret"
    body = seen["body"]
    assert isinstance(body, dict)
    assert "systemInstruction" in body
    assert body["contents"][1]["role"] == "model"


def test_anthropic_provider_maps_system_and_usage() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": "anthropic-patch"}],
                "usage": {"input_tokens": 300, "output_tokens": 80},
            },
        )

    provider = AnthropicProvider(
        endpoint="https://api.anthropic.test",
        api_key="ant-secret",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        sleep_fn=lambda _: None,
    )
    comp = provider.complete(
        [Message(role="system", content="sys"), Message(role="user", content="fix")],
        model="claude-sonnet-4-5",
        temperature=0.0,
        max_tokens=1024,
    )
    assert comp.text == "anthropic-patch"
    assert comp.prompt_tokens == 300
    assert comp.completion_tokens == 80
    headers = seen["headers"]
    assert isinstance(headers, dict)
    assert headers["x-api-key"] == "ant-secret"
    assert "anthropic-version" in headers
    body = seen["body"]
    assert isinstance(body, dict) and body["system"] == "sys"


def test_retries_on_429_and_503_with_backoff_and_fails_fast_on_400() -> None:
    attempts = 0
    sleeps: list[float] = []

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0.5"}, json={"error": "rate"})
        if attempts == 2:
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    provider = OpenAICompatibleProvider(
        endpoint="https://api.openai.test/v1",
        api_key="sk",
        client=httpx.Client(transport=httpx.MockTransport(flaky_handler)),
        sleep_fn=sleeps.append,
        max_retries=3,
    )
    comp = provider.complete(
        [Message(role="user", content="x")], model="m", temperature=0.0, max_tokens=8
    )
    assert comp.text == "ok"
    assert attempts == 3
    assert len(sleeps) == 2

    bad_calls = 0

    def bad_handler(request: httpx.Request) -> httpx.Response:
        nonlocal bad_calls
        bad_calls += 1
        return httpx.Response(400, json={"error": "bad request"})

    bad_provider = OpenAICompatibleProvider(
        endpoint="https://api.openai.test/v1",
        api_key="sk",
        client=httpx.Client(transport=httpx.MockTransport(bad_handler)),
        sleep_fn=lambda _: None,
        max_retries=3,
    )
    with pytest.raises(httpx.HTTPStatusError):
        bad_provider.complete(
            [Message(role="user", content="x")], model="m", temperature=0.0, max_tokens=8
        )
    assert bad_calls == 1

    # Daily TPD quota exhaustion must fail fast rather than sleeping through retries.
    tpd_calls = 0
    tpd_sleeps: list[float] = []

    def tpd_handler(request: httpx.Request) -> httpx.Response:
        nonlocal tpd_calls
        tpd_calls += 1
        return httpx.Response(
            429,
            headers={"Retry-After": "3600"},
            json={"error": {"message": "Rate limit reached: tokens per day (TPD)"}},
        )

    tpd_provider = OpenAICompatibleProvider(
        endpoint="https://api.groq.test/openai/v1",
        api_key="sk",
        client=httpx.Client(transport=httpx.MockTransport(tpd_handler)),
        sleep_fn=tpd_sleeps.append,
        max_retries=5,
    )
    with pytest.raises(httpx.HTTPStatusError):
        tpd_provider.complete(
            [Message(role="user", content="x")], model="m", temperature=0.0, max_tokens=8
        )
    assert tpd_calls == 1
    assert tpd_sleeps == []


def test_factory_builds_hosted_providers_and_enforces_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_OPENAI_KEY", "sk-1")
    monkeypatch.setenv("TEST_GEMINI_KEY", "gm-1")
    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "an-1")

    oa = build_provider(
        ModelConfig(
            provider="openai",
            endpoint="https://api.openai.com/v1",
            model="gpt-4o",
            api_key_env="TEST_OPENAI_KEY",
        )
    )
    assert isinstance(oa, OpenAICompatibleProvider)
    assert isinstance(
        build_embedding_provider(
            ModelConfig(
                provider="openai",
                endpoint="https://api.openai.com/v1",
                model="text-embedding-3-small",
                api_key_env="TEST_OPENAI_KEY",
            )
        ),
        OpenAICompatibleProvider,
    )

    gm = build_provider(
        ModelConfig(
            provider="gemini",
            endpoint="https://generativelanguage.googleapis.com/v1beta",
            model="gemini-2.5-pro",
            api_key_env="TEST_GEMINI_KEY",
        )
    )
    assert isinstance(gm, GeminiProvider)

    an = build_provider(
        ModelConfig(
            provider="anthropic",
            endpoint="https://api.anthropic.com",
            model="claude-sonnet-4-5",
            api_key_env="TEST_ANTHROPIC_KEY",
        )
    )
    assert isinstance(an, AnthropicProvider)

    monkeypatch.delenv("MISSING_KEY", raising=False)
    with pytest.raises(ValueError, match="MISSING_KEY"):
        build_provider(ModelConfig(provider="openai", model="gpt-4o", api_key_env="MISSING_KEY"))


def test_usage_tracker_records_llm_client_tokens_latency_and_cost() -> None:
    class FixedProvider:
        def complete(self, messages, *, model, temperature, max_tokens, **kw) -> Completion:  # type: ignore[no-untyped-def]
            return Completion(
                text="ok",
                model=model,
                prompt_tokens=1_000,
                completion_tokens=500,
                latency_ms=42,
            )

    cfg = ModelConfig(
        provider="openai",
        model="gpt-4o",
        input_cost_per_1m=2.50,
        output_cost_per_1m=10.00,
    )
    client = LLMClient(FixedProvider(), cfg)
    tracker = UsageTracker()
    with active_usage_scope(tracker):
        client.complete([Message(role="user", content="hello")])

    summary = tracker.summary()
    assert summary["calls"] == 1
    assert summary["prompt_tokens"] == 1_000
    assert summary["completion_tokens"] == 500
    assert summary["total_tokens"] == 1_500
    assert summary["llm_latency_ms"] == 42
    # 1000/1e6 * 2.5 + 500/1e6 * 10.0 = 0.0025 + 0.005 = 0.0075
    assert summary["cost_usd"] == pytest.approx(0.0075)
    assert estimate_cost_usd("llama3.1:8b", 10_000, 2_000) == 0.0
