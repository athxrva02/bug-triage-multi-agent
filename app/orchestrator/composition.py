"""Composition root: wire Phase 2 agents, sandbox, store, and orchestrator.

This is the one place concrete implementations are assembled from config. It is
constructed lazily (no Docker ping or DB connection at import) so the module
imports even where the real backends are absent; the connections are only made
when a run actually executes.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.agents.bisection import GitBisectionAgent
from app.agents.coverage import ProfileCoverageCollector
from app.agents.fix import LLMFixAgent
from app.agents.localize import LLMLocalizeAgent
from app.agents.regression import SandboxRegressionProbe
from app.agents.reproduction import LLMReproSynthesizer, ReproductionAgent
from app.agents.triage import (
    DuplicateFinder,
    IssueVectorIndex,
    NullDuplicateFinder,
    PgVectorDuplicateFinder,
    RuleBasedTriageAgent,
    Taxonomy,
)
from app.agents.types import BugReport
from app.agents.validation import LLMReviewer, ValidationAgent
from app.config.settings import Settings
from app.db.store import SqlStore
from app.orchestrator.confidence import GateConfig
from app.orchestrator.dag import Agents, Orchestrator, RunOutcome
from app.providers.factory import build_embedding_provider, build_llm_client
from app.sandbox.config import SandboxConfig
from app.sandbox.gvisor import GvisorSandbox
from app.sandbox.interface import Sandbox
from app.sandbox.profiles import SandboxLanguageDetector
from app.vcs.publisher import GitHubDraftPRPublisher, LocalDraftPRPublisher, PullRequestPublisher

# Coarse default taxonomy (spec Section 5) when a repo has none configured.
_DEFAULT_TAXONOMY = Taxonomy(
    components={
        "build": ["build", "compile", "setup.py", "pyproject", "maven", "gradle"],
        "api": ["endpoint", "http", "request", "route", "api"],
        "tests": ["test", "pytest", "junit", "assert"],
        "docs": ["docs", "documentation", "readme"],
    },
    default="runtime",
)


def _build_duplicate_finder(
    settings: Settings, vector_index: IssueVectorIndex | None
) -> DuplicateFinder:
    if vector_index is None:
        return NullDuplicateFinder()
    try:
        embedder = build_embedding_provider(settings.agents.embedding)
    except ValueError:
        return NullDuplicateFinder()
    return PgVectorDuplicateFinder(
        embedder,
        vector_index,
        model=settings.agents.embedding.model,
    )


def _build_agents(settings: Settings, *, vector_index: IssueVectorIndex | None = None) -> Agents:
    """Phase 3+ agents, each built with its own configured model (spec Section 9)."""
    agents = settings.agents
    return Agents(
        triage=RuleBasedTriageAgent(
            _DEFAULT_TAXONOMY,
            _build_duplicate_finder(settings, vector_index),
        ),
        reproduction=ReproductionAgent(
            LLMReproSynthesizer(build_llm_client(agents.reproduction)),
            settings.reproduction.n_runs,
            detector=SandboxLanguageDetector(),
        ),
        bisection=GitBisectionAgent(
            max_skip_ratio=settings.bisection.max_skip_ratio,
            probe=SandboxRegressionProbe(),
        ),
        localize=LLMLocalizeAgent(build_llm_client(agents.fix), ProfileCoverageCollector()),
        fix=LLMFixAgent(
            build_llm_client(agents.fix),
            build_llm_client(agents.selection),
            k=settings.fix.k,
            max_repair_turns=settings.fix.max_repair_turns,
            max_context_chars=settings.fix.max_context_chars,
        ),
        validation=ValidationAgent(LLMReviewer(build_llm_client(agents.reviewer))),
    )


def build_orchestrator(
    settings: Settings,
    *,
    docker_client: Any | None = None,
    session_factory: sessionmaker[Any] | None = None,
) -> Orchestrator:
    """Assemble the Phase 2 orchestrator from config and (lazy) backends."""
    if session_factory is None:
        session_factory = sessionmaker(create_engine(settings.database_url))
    store = SqlStore(session_factory)

    def sandbox_factory() -> Sandbox:
        import docker  # local import so the module loads without Docker present

        client = docker_client or docker.from_env()
        return GvisorSandbox(SandboxConfig(), client)

    return Orchestrator(
        agents=_build_agents(settings, vector_index=store),
        sandbox_factory=sandbox_factory,
        store=store,
        publisher=_publisher(),
        threshold=settings.confidence.threshold,
        gate_config=GateConfig(),
    )


def _publisher() -> PullRequestPublisher:
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        return GitHubDraftPRPublisher(token=token)
    return LocalDraftPRPublisher()


def build_run_pipeline(orchestrator: Orchestrator) -> Callable[[BugReport], RunOutcome]:
    return orchestrator.run
