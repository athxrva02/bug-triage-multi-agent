"""Unit tests for PgVectorDuplicateFinder (offline vector repository seam)."""

from __future__ import annotations

from app.agents.triage import PgVectorDuplicateFinder, RuleBasedTriageAgent, Taxonomy
from app.agents.types import BugReport, DuplicateMatch


class FakeEmbedder:
    def __init__(
        self, vectors: dict[str, list[float]] | None = None, *, fail: bool = False
    ) -> None:
        self._vectors = vectors or {}
        self._fail = fail
        self.calls: list[tuple[list[str], str]] = []

    def embed(self, texts: list[str], *, model: str) -> list[list[float]]:
        self.calls.append((list(texts), model))
        if self._fail:
            raise RuntimeError("embedding service offline")
        return [self._vectors.get(t, [1.0, 0.0]) for t in texts]


class InMemoryVectorIndex:
    """In-memory stand-in for Postgres pgvector cosine search."""

    def __init__(self, hits: list[DuplicateMatch]) -> None:
        self._hits = hits
        self.indexed: list[tuple[str, str, str, list[float]]] = []

    def search_similar(
        self, repo: str, embedding: list[float], *, top_k: int = 5
    ) -> list[DuplicateMatch]:
        return self._hits[:top_k]

    def upsert_issue_embedding(
        self, repo: str, issue_ref: str, title: str, embedding: list[float]
    ) -> None:
        self.indexed.append((repo, issue_ref, title, embedding))


def test_pgvector_duplicate_finder_returns_top_matches_and_short_circuits() -> None:
    index = InMemoryVectorIndex(
        [DuplicateMatch(issue_ref="#19", score=0.96), DuplicateMatch(issue_ref="#4", score=0.51)]
    )
    embedder = FakeEmbedder()
    finder = PgVectorDuplicateFinder(embedder, index, model="nomic-embed-text", top_k=5)
    triage = RuleBasedTriageAgent(Taxonomy(components={}, default="runtime"), finder)

    report = BugReport(
        repo="octo/repo",
        base_ref="main",
        source="github_issue",
        source_ref="#55",
        title="Crash on empty input",
        body="IndexError",
    )
    record = triage.triage(report)
    assert record.is_duplicate is True
    assert record.duplicate_of == "#19"
    assert record.duplicate_confidence == 0.96
    assert embedder.calls[0][1] == "nomic-embed-text"


def test_pgvector_duplicate_finder_indexes_issue_and_falls_back_on_error() -> None:
    index = InMemoryVectorIndex([])
    embedder = FakeEmbedder()
    finder = PgVectorDuplicateFinder(embedder, index, model="nomic-embed-text")
    report = BugReport(
        repo="octo/repo",
        base_ref="main",
        source="github_issue",
        source_ref="#55",
        title="New bug",
        body="details",
    )
    finder.index_issue(report)
    assert len(index.indexed) == 1
    assert index.indexed[0][0] == "octo/repo"
    assert index.indexed[0][1] == "#55"

    broken = PgVectorDuplicateFinder(FakeEmbedder(fail=True), index, model="nomic-embed-text")
    assert broken.find(report) == []
    # Triage indexes non-duplicate issues automatically and tolerates indexing failures.
    triage_ok = RuleBasedTriageAgent(Taxonomy(components={}, default="runtime"), finder)
    triage_ok.triage(report)
    assert len(index.indexed) == 2

    triage_broken = RuleBasedTriageAgent(Taxonomy(components={}, default="runtime"), broken)
    rec = triage_broken.triage(report)
    assert rec.is_duplicate is False
