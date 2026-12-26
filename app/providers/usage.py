"""Structured LLM token usage, latency, and USD cost tracking.

Uses a ``contextvars.ContextVar`` scope so every :class:`LLMClient` call inside
an orchestrator node automatically records prompt/completion tokens, latency,
and estimated cost without changing agent protocols.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

# Reference pricing in USD per 1M tokens (input, output). Config overrides on
# ModelConfig take precedence; unknown/local models default to $0.00.
_DEFAULT_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "o3-mini": (1.10, 4.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-opus-4": (15.00, 75.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
}


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
) -> float:
    """Estimate USD cost for a completion from explicit or reference pricing."""
    in_rate = input_cost_per_1m
    out_rate = output_cost_per_1m
    if in_rate is None or out_rate is None:
        ref_in, ref_out = _lookup_reference_pricing(model)
        in_rate = ref_in if in_rate is None else in_rate
        out_rate = ref_out if out_rate is None else out_rate
    return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0


def _lookup_reference_pricing(model: str) -> tuple[float, float]:
    lowered = model.lower()
    # Strip provider prefix such as "openai/gpt-4o" or "anthropic/claude-..."
    if "/" in lowered:
        lowered = lowered.rsplit("/", 1)[1]
    for prefix, rates in _DEFAULT_PRICING_PER_1M.items():
        if lowered == prefix or lowered.startswith(prefix + "-"):
            return rates
    return (0.0, 0.0)


@dataclass(frozen=True)
class UsageRecord:
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    cost_usd: float


@dataclass
class UsageTracker:
    """Collects LLM usage records within an execution scope (node or run)."""

    records: list[UsageRecord] = field(default_factory=list)

    def add(self, record: UsageRecord) -> None:
        self.records.append(record)

    @property
    def prompt_tokens(self) -> int:
        return sum(r.prompt_tokens for r in self.records)

    @property
    def completion_tokens(self) -> int:
        return sum(r.completion_tokens for r in self.records)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def llm_latency_ms(self) -> int:
        return sum(r.latency_ms for r in self.records)

    @property
    def cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.records)

    @property
    def primary_model(self) -> str | None:
        return self.records[-1].model if self.records else None

    def summary(self) -> dict[str, object]:
        return {
            "calls": len(self.records),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "llm_latency_ms": self.llm_latency_ms,
            "cost_usd": round(self.cost_usd, 6),
        }


_ACTIVE_TRACKERS: ContextVar[tuple[UsageTracker, ...]] = ContextVar(
    "active_usage_trackers", default=()
)


@contextmanager
def active_usage_scope(tracker: UsageTracker) -> Iterator[UsageTracker]:
    """Push ``tracker`` onto the active usage stack for nested run/node tracking."""
    current = _ACTIVE_TRACKERS.get()
    token = _ACTIVE_TRACKERS.set((*current, tracker))
    try:
        yield tracker
    finally:
        _ACTIVE_TRACKERS.reset(token)


def record_usage(record: UsageRecord) -> None:
    """Broadcast one LLM call's usage to all active scopes (node + enclosing run)."""
    for tracker in _ACTIVE_TRACKERS.get():
        tracker.add(record)
