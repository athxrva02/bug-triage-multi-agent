"""Phase 2 rule-based Triage agent (spec Section 5).

Deterministic, offline severity and component classification plus a pluggable
duplicate finder. The duplicate finder is a seam: Phase 2 defaults to "no
duplicates"; Phase 3 injects a pgvector semantic-search implementation behind the
same ``DuplicateFinder`` protocol. High-confidence duplicates short-circuit to an
escalation note rather than proceeding down the pipeline.
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

from pydantic import BaseModel

from app.agents.types import BugReport, DuplicateMatch, Severity, TriageRecord
from app.providers.base import EmbeddingProvider

logger = logging.getLogger(__name__)

# Ordered most- to least-severe: first matching bucket wins.
_SEVERITY_KEYWORDS: list[tuple[Severity, tuple[str, ...]]] = [
    (Severity.CRITICAL, ("crash", "segfault", "data loss", "corruption", "security", "cve")),
    (Severity.HIGH, ("exception", "error", "traceback", "fails", "broken", "regression")),
    (Severity.LOW, ("typo", "cosmetic", "docs", "documentation")),
]


class Taxonomy(BaseModel):
    """Per-repo component taxonomy (spec Section 5). Configured, not free-form."""

    components: dict[str, list[str]]
    default: str = "unknown"

    def classify(self, text: str) -> str:
        lowered = text.lower()
        for component, keywords in self.components.items():
            if any(kw in lowered for kw in keywords):
                return component
        return self.default


@runtime_checkable
class DuplicateFinder(Protocol):
    def find(self, report: BugReport) -> list[DuplicateMatch]:
        """Return candidate duplicate issues, most similar first."""
        ...


class NullDuplicateFinder:
    """Default finder: never reports a duplicate (Phase 2)."""

    def find(self, report: BugReport) -> list[DuplicateMatch]:
        return []


@runtime_checkable
class IssueVectorIndex(Protocol):
    """Persistence seam for pgvector issue embedding lookup and indexing."""

    def search_similar(
        self, repo: str, embedding: list[float], *, top_k: int = 5
    ) -> list[DuplicateMatch]: ...

    def upsert_issue_embedding(
        self, repo: str, issue_ref: str, title: str, embedding: list[float]
    ) -> None: ...


class PgVectorDuplicateFinder:
    """Semantic duplicate finder backed by ``EmbeddingProvider`` + Postgres ``pgvector``."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_index: IssueVectorIndex,
        *,
        model: str,
        top_k: int = 5,
    ) -> None:
        self._embedder = embedding_provider
        self._index = vector_index
        self._model = model
        self._top_k = top_k

    def find(self, report: BugReport) -> list[DuplicateMatch]:
        text = f"{report.title}\n{report.body}".strip()
        if not text:
            return []
        try:
            vectors = self._embedder.embed([text], model=self._model)
            if not vectors:
                return []
            try:
                matches = self._index.search_similar(
                    report.repo,
                    vectors[0],
                    top_k=self._top_k,
                    exclude_issue_ref=report.source_ref,  # type: ignore[call-arg]
                )
            except TypeError:
                matches = self._index.search_similar(report.repo, vectors[0], top_k=self._top_k)
        except Exception:
            logger.warning("pgvector duplicate lookup failed; falling back to empty matches")
            return []
        # Exclude exact self-match if the incoming issue was already indexed.
        if report.source_ref:
            matches = [m for m in matches if m.issue_ref != report.source_ref]
        return matches

    def index_issue(self, report: BugReport) -> None:
        """Persist the report's embedding so future reports can match against it."""
        if not report.source_ref:
            return
        text = f"{report.title}\n{report.body}".strip()
        if not text:
            return
        try:
            vectors = self._embedder.embed([text], model=self._model)
            if vectors:
                self._index.upsert_issue_embedding(
                    report.repo, report.source_ref, report.title, vectors[0]
                )
        except Exception:
            logger.warning("pgvector issue indexing failed; continuing without indexing")


class RuleBasedTriageAgent:
    """Keyword severity + taxonomy component mapping + duplicate short-circuit."""

    def __init__(
        self,
        taxonomy: Taxonomy,
        duplicate_finder: DuplicateFinder | None = None,
        *,
        duplicate_threshold: float = 0.9,
    ) -> None:
        self._taxonomy = taxonomy
        self.duplicate_finder: DuplicateFinder = duplicate_finder or NullDuplicateFinder()
        self._duplicate_threshold = duplicate_threshold

    def triage(self, report: BugReport) -> TriageRecord:
        text = f"{report.title}\n{report.body}\n{' '.join(report.labels)}"
        severity = self._severity(text)
        component = self._taxonomy.classify(text)

        matches = self.duplicate_finder.find(report)
        top = matches[0] if matches else None
        is_duplicate = top is not None and top.score >= self._duplicate_threshold
        if not is_duplicate and hasattr(self.duplicate_finder, "index_issue"):
            self.duplicate_finder.index_issue(report)

        return TriageRecord(
            severity=severity,
            component=component,
            is_duplicate=is_duplicate,
            duplicate_confidence=top.score if top else 0.0,
            duplicate_of=top.issue_ref if (is_duplicate and top is not None) else None,
            top_matches=matches,
        )

    @staticmethod
    def _severity(text: str) -> Severity:
        lowered = text.lower()
        for severity, keywords in _SEVERITY_KEYWORDS:
            if any(kw in lowered for kw in keywords):
                return severity
        return Severity.MEDIUM
