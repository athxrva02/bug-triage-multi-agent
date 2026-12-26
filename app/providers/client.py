"""A provider bound to one agent's model config.

Pairs an :class:`LLMProvider` with the :class:`ModelConfig` for a specific agent
so callers issue ``client.complete(messages)`` without repeating the model name
and sampling parameters. Automatically records token usage, latency, and USD
cost into any active :class:`UsageTracker` scope.
"""

from __future__ import annotations

import time

from app.config.settings import ModelConfig
from app.providers.base import Completion, LLMProvider, Message
from app.providers.usage import UsageRecord, estimate_cost_usd, record_usage


class LLMClient:
    def __init__(self, provider: LLMProvider, config: ModelConfig) -> None:
        self._provider = provider
        self._config = config

    @property
    def model(self) -> str:
        return self._config.model

    def complete(self, messages: list[Message]) -> Completion:
        started = time.monotonic()
        completion = self._provider.complete(
            messages,
            model=self._config.model,
            temperature=self._config.temperature,
            max_tokens=self._config.max_tokens,
        )
        latency_ms = (
            completion.latency_ms
            if completion.latency_ms is not None
            else int((time.monotonic() - started) * 1000)
        )
        prompt_tokens = completion.prompt_tokens or 0
        completion_tokens = completion.completion_tokens or 0
        cost = estimate_cost_usd(
            completion.model,
            prompt_tokens,
            completion_tokens,
            input_cost_per_1m=self._config.input_cost_per_1m,
            output_cost_per_1m=self._config.output_cost_per_1m,
        )
        record_usage(
            UsageRecord(
                model=completion.model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=latency_ms,
                cost_usd=cost,
            )
        )
        return completion
