"""Build providers from config (spec Section 9).

Selects the backend by ``config.provider``. Local Ollama is the default; hosted
adapters (OpenAI-compatible, Gemini, Anthropic) register here without any change
to agent code. Different agents can use different providers because each is built
from its own :class:`ModelConfig`.
"""

from __future__ import annotations

from app.config.settings import ModelConfig
from app.providers.base import EmbeddingProvider, LLMProvider
from app.providers.client import LLMClient
from app.providers.hosted import (
    AnthropicProvider,
    GeminiProvider,
    OpenAICompatibleProvider,
)
from app.providers.ollama import OllamaProvider

_DEFAULT_ENDPOINTS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "anthropic": "https://api.anthropic.com",
}
_LOCAL_OLLAMA_ENDPOINT = "http://localhost:11434"


def _resolve_endpoint(config: ModelConfig) -> str:
    if config.endpoint == _LOCAL_OLLAMA_ENDPOINT and config.provider in _DEFAULT_ENDPOINTS:
        return _DEFAULT_ENDPOINTS[config.provider]
    return config.endpoint


def _require_api_key(config: ModelConfig) -> str:
    key = config.resolve_api_key()
    if not key:
        env_hint = config.api_key_env or "<unset api_key_env>"
        raise ValueError(
            f"provider {config.provider!r} requires API key from environment variable {env_hint!r}"
        )
    return key


def build_provider(config: ModelConfig) -> LLMProvider:
    provider = config.provider.lower()
    if provider == "ollama":
        return OllamaProvider(endpoint=config.endpoint)
    if provider in {"openai", "openrouter"}:
        return OpenAICompatibleProvider(
            endpoint=_resolve_endpoint(config),
            api_key=_require_api_key(config),
        )
    if provider in {"openai_compatible", "vllm"}:
        api_key = _require_api_key(config) if config.api_key_env else None
        return OpenAICompatibleProvider(endpoint=config.endpoint, api_key=api_key)
    if provider == "gemini":
        return GeminiProvider(
            endpoint=_resolve_endpoint(config),
            api_key=_require_api_key(config),
        )
    if provider == "anthropic":
        return AnthropicProvider(
            endpoint=_resolve_endpoint(config),
            api_key=_require_api_key(config),
        )
    raise ValueError(
        f"unsupported LLM provider: {config.provider!r} "
        "(supported: ollama, openai, openai_compatible, openrouter, vllm, gemini, anthropic)"
    )


def build_embedding_provider(config: ModelConfig) -> EmbeddingProvider:
    provider = config.provider.lower()
    if provider == "ollama":
        return OllamaProvider(endpoint=config.endpoint)
    if provider in {"openai", "openrouter"}:
        return OpenAICompatibleProvider(
            endpoint=_resolve_endpoint(config),
            api_key=_require_api_key(config),
        )
    if provider in {"openai_compatible", "vllm"}:
        api_key = _require_api_key(config) if config.api_key_env else None
        return OpenAICompatibleProvider(endpoint=config.endpoint, api_key=api_key)
    if provider == "gemini":
        return GeminiProvider(
            endpoint=_resolve_endpoint(config),
            api_key=_require_api_key(config),
        )
    raise ValueError(
        f"unsupported embedding provider: {config.provider!r} "
        "(supported: ollama, openai, openai_compatible, openrouter, vllm, gemini)"
    )


def build_llm_client(config: ModelConfig) -> LLMClient:
    return LLMClient(build_provider(config), config)
