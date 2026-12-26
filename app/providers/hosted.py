"""Hosted LLM & embedding provider adapters (OpenAI-compatible, Gemini, Anthropic).

Uses ``httpx`` directly (zero extra vendor SDK dependencies) with exponential
backoff on HTTP 429 / 5xx and transient transport errors. Credentials are
supplied at construction from environment variables resolved by ``ModelConfig``
and are sent in request headers (never URL query strings).
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

import httpx

from app.providers.base import Completion, Message

_DEFAULT_TIMEOUT = 180.0
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
_DURATION_TOKEN_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m)")


def _post_with_retry(
    client: httpx.Client,
    url: str,
    *,
    headers: dict[str, str],
    json_body: dict[str, Any],
    max_retries: int,
    base_backoff: float,
    sleep_fn: Callable[[float], None],
) -> tuple[httpx.Response, int]:
    """POST with bounded exponential backoff on 429/5xx and transport errors."""
    started = time.monotonic()
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = client.post(url, headers=headers, json=json_body)
        except httpx.TransportError as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            sleep_fn(base_backoff * (2**attempt))
            continue

        if response.status_code in _RETRYABLE_STATUS and attempt < max_retries:
            if response.status_code == 429 and _is_daily_quota_exhausted(response):
                response.raise_for_status()
            delay = _retry_delay(response, base_backoff * (2**attempt))
            sleep_fn(delay)
            continue

        response.raise_for_status()
        latency_ms = int((time.monotonic() - started) * 1000)
        return response, latency_ms

    assert last_exc is not None  # pragma: no cover
    raise last_exc


def _parse_duration_seconds(raw: str) -> float | None:
    """Parse numeric seconds or Go-style durations (e.g. '4.2s', '1m5s', '500ms')."""
    text = raw.strip()
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    matches = _DURATION_TOKEN_RE.findall(text)
    if not matches:
        return None
    total = 0.0
    for val_s, unit in matches:
        val = float(val_s)
        if unit == "ms":
            total += val / 1000.0
        elif unit == "s":
            total += val
        elif unit == "m":
            total += val * 60.0
    return total


def _is_daily_quota_exhausted(response: httpx.Response) -> bool:
    """Return True when a 429 indicates an exhausted daily quota (TPD/RPD) rather than TPM."""
    retry_after = response.headers.get("Retry-After")
    if retry_after is not None:
        parsed = _parse_duration_seconds(retry_after)
        if parsed is not None and parsed > 180.0:
            return True
    body = (response.text or "").lower()
    return any(
        marker in body
        for marker in ("tokens per day", "requests per day", "(tpd)", "(rpd)", "daily limit")
    )


def _retry_delay(response: httpx.Response, default: float) -> float:
    for header in ("Retry-After", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
        val = response.headers.get(header)
        if val is not None:
            parsed = _parse_duration_seconds(val)
            if parsed is not None:
                return min(65.0, max(0.5, parsed))
    return min(65.0, default)


class OpenAICompatibleProvider:
    """Adapter for OpenAI, OpenRouter, vLLM, and OpenAI-compatible HTTP APIs."""

    def __init__(
        self,
        endpoint: str = "https://api.openai.com/v1",
        *,
        api_key: str | None = None,
        client: httpx.Client | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
        max_retries: int = 5,
        base_backoff: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._endpoint = endpoint.rstrip("/")
        self._api_key = api_key
        self._client = client or httpx.Client(timeout=timeout)
        self._max_retries = max_retries
        self._base_backoff = base_backoff
        self._sleep = sleep_fn

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        **kw: object,
    ) -> Completion:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        response, latency_ms = _post_with_retry(
            self._client,
            f"{self._endpoint}/chat/completions",
            headers=self._headers(),
            json_body=payload,
            max_retries=self._max_retries,
            base_backoff=self._base_backoff,
            sleep_fn=self._sleep,
        )
        data = response.json()
        choices = data.get("choices") or []
        text = str(choices[0]["message"].get("content") or "") if choices else ""
        usage = data.get("usage") or {}
        return Completion(
            text=text,
            model=str(data.get("model", model)),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            latency_ms=latency_ms,
        )

    def embed(self, texts: list[str], *, model: str) -> list[list[float]]:
        payload: dict[str, Any] = {"model": model, "input": texts}
        response, _ = _post_with_retry(
            self._client,
            f"{self._endpoint}/embeddings",
            headers=self._headers(),
            json_body=payload,
            max_retries=self._max_retries,
            base_backoff=self._base_backoff,
            sleep_fn=self._sleep,
        )
        data = response.json()
        items = sorted(data["data"], key=lambda item: int(item.get("index", 0)))
        return [list(item["embedding"]) for item in items]


class GeminiProvider:
    """Adapter for the Google Gemini Generative Language REST API."""

    def __init__(
        self,
        endpoint: str = "https://generativelanguage.googleapis.com/v1beta",
        *,
        api_key: str,
        client: httpx.Client | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
        max_retries: int = 5,
        base_backoff: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._endpoint = endpoint.rstrip("/")
        self._api_key = api_key
        self._client = client or httpx.Client(timeout=timeout)
        self._max_retries = max_retries
        self._base_backoff = base_backoff
        self._sleep = sleep_fn

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        **kw: object,
    ) -> Completion:
        system_parts = [m.content for m in messages if m.role == "system"]
        contents = [
            {
                "role": "model" if m.role == "assistant" else "user",
                "parts": [{"text": m.content}],
            }
            for m in messages
            if m.role != "system"
        ]
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        response, latency_ms = _post_with_retry(
            self._client,
            f"{self._endpoint}/models/{model}:generateContent",
            headers=self._headers(),
            json_body=payload,
            max_retries=self._max_retries,
            base_backoff=self._base_backoff,
            sleep_fn=self._sleep,
        )
        data = response.json()
        candidates = data.get("candidates") or []
        parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        usage = data.get("usageMetadata") or {}
        return Completion(
            text=text,
            model=model,
            prompt_tokens=usage.get("promptTokenCount"),
            completion_tokens=usage.get("candidatesTokenCount"),
            latency_ms=latency_ms,
        )

    def embed(self, texts: list[str], *, model: str) -> list[list[float]]:
        model_ref = model if model.startswith("models/") else f"models/{model}"
        payload: dict[str, Any] = {
            "requests": [{"model": model_ref, "content": {"parts": [{"text": t}]}} for t in texts]
        }
        response, _ = _post_with_retry(
            self._client,
            f"{self._endpoint}/{model_ref}:batchEmbedContents",
            headers=self._headers(),
            json_body=payload,
            max_retries=self._max_retries,
            base_backoff=self._base_backoff,
            sleep_fn=self._sleep,
        )
        data = response.json()
        return [list(item["values"]) for item in data["embeddings"]]


class AnthropicProvider:
    """Adapter for the Anthropic Messages REST API."""

    def __init__(
        self,
        endpoint: str = "https://api.anthropic.com",
        *,
        api_key: str,
        client: httpx.Client | None = None,
        timeout: float = _DEFAULT_TIMEOUT,
        max_retries: int = 5,
        base_backoff: float = 2.0,
        sleep_fn: Callable[[float], None] = time.sleep,
        anthropic_version: str = "2023-06-01",
    ) -> None:
        self._endpoint = endpoint.rstrip("/")
        self._api_key = api_key
        self._client = client or httpx.Client(timeout=timeout)
        self._max_retries = max_retries
        self._base_backoff = base_backoff
        self._sleep = sleep_fn
        self._version = anthropic_version

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-api-key": self._api_key,
            "anthropic-version": self._version,
        }

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        **kw: object,
    ) -> Completion:
        system_parts = [m.content for m in messages if m.role == "system"]
        chat = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]
        payload: dict[str, Any] = {
            "model": model,
            "messages": chat,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        response, latency_ms = _post_with_retry(
            self._client,
            f"{self._endpoint}/v1/messages",
            headers=self._headers(),
            json_body=payload,
            max_retries=self._max_retries,
            base_backoff=self._base_backoff,
            sleep_fn=self._sleep,
        )
        data = response.json()
        blocks = data.get("content") or []
        text = "".join(
            str(b.get("text", ""))
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        )
        usage = data.get("usage") or {}
        return Completion(
            text=text,
            model=str(data.get("model", model)),
            prompt_tokens=usage.get("input_tokens"),
            completion_tokens=usage.get("output_tokens"),
            latency_ms=latency_ms,
        )
