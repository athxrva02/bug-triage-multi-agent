"""Typed configuration surface (spec Section 9).

All model names, endpoints, sampling parameters, and pipeline tunables live here
and are loaded from a YAML file plus the environment. Nothing in the codebase
hard-codes a model, endpoint, credential, or the escalation threshold.

Secrets are never stored in config: a model config names an *environment
variable* (``api_key_env``) and resolves the value on demand.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator

_ENV_VAR_NAME_RE = re.compile(r"^[A-Z_][A-Z0-9_]*$")


class ModelConfig(BaseModel):
    """Provider + model + sampling for a single agent's LLM calls."""

    provider: str = "ollama"
    endpoint: str = "http://localhost:11434"
    api_key_env: str | None = None
    model: str
    temperature: float = 0.2
    max_tokens: int = 2048
    input_cost_per_1m: float | None = None
    output_cost_per_1m: float | None = None

    def resolve_api_key(self) -> str | None:
        """Read the credential from the environment; never persisted in config."""
        if self.api_key_env is None:
            return None
        return os.environ.get(self.api_key_env)


class AgentsConfig(BaseModel):
    """Per-agent model config; agents may use different models and providers."""

    triage: ModelConfig
    reproduction: ModelConfig
    fix: ModelConfig
    selection: ModelConfig
    reviewer: ModelConfig
    embedding: ModelConfig


class FixConfig(BaseModel):
    k: int = Field(default=4, ge=1)
    max_repair_turns: int = Field(default=2, ge=0)
    max_context_chars: int = Field(default=32_000, ge=1000)


class ReproductionConfig(BaseModel):
    n_runs: int = Field(default=5, ge=1)


class BisectionConfig(BaseModel):
    max_skip_ratio: float = Field(default=0.5, ge=0.0, le=1.0)


class ConfidenceConfig(BaseModel):
    # Calibrated by the threshold sweep and persisted as an artifact; the code
    # only ever reads it from here, never inlines a value.
    threshold: float = Field(default=0.7, ge=0.0, le=1.0)


class SandboxSettings(BaseModel):
    """Pluggable sandbox backend configuration.

    - ``gvisor`` (default): local Docker with gVisor ``runsc`` runtime (Linux /
      Colima-with-runsc). Never falls back to ``runc``.
    - ``remote_microvm``: OS-agnostic remote Firecracker/gVisor microVM service
      over HTTPS (no local Docker required; runs identically on macOS/Windows/Linux).
    - ``docker_vm``: explicit opt-in for macOS/Windows desktop Docker VMs where
      hardware VM isolation sits underneath hardened containers.
    """

    backend: Literal["gvisor", "remote_microvm", "docker_vm"] = "gvisor"
    image: str = "python:3.12-slim"
    runtime: str = "runsc"
    cpu_limit: float = Field(default=2.0, gt=0)
    mem_limit: str = "2g"
    pids_limit: int = Field(default=512, gt=0)
    timeout_seconds: int = Field(default=300, gt=0)
    remote_endpoint: str | None = None
    remote_api_key_env: str | None = None

    @field_validator("remote_api_key_env")
    @classmethod
    def _validate_env_var_name(cls, v: str | None) -> str | None:
        if v is not None and not _ENV_VAR_NAME_RE.match(v):
            raise ValueError(
                "remote_api_key_env must be an environment variable name (e.g. SANDBOX_API_KEY), "
                "never a raw secret value"
            )
        return v

    def resolve_remote_api_key(self) -> str | None:
        """Read the remote microVM credential from env; never persisted in config."""
        if self.remote_api_key_env is None:
            return None
        return os.environ.get(self.remote_api_key_env)


class Settings(BaseModel):
    """Top-level application configuration."""

    database_url: str
    agents: AgentsConfig
    sandbox: SandboxSettings = SandboxSettings()
    fix: FixConfig = FixConfig()
    reproduction: ReproductionConfig = ReproductionConfig()
    bisection: BisectionConfig = BisectionConfig()
    confidence: ConfidenceConfig = ConfidenceConfig()


def load_settings(path: str | Path) -> Settings:
    """Load :class:`Settings` from a YAML file.

    The database URL may be overridden by the ``DATABASE_URL`` environment
    variable so secrets and deploy-specific endpoints stay out of the file.
    """
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text()) or {}
    if env_db := os.environ.get("DATABASE_URL"):
        raw["database_url"] = env_db
    return Settings.model_validate(raw)
