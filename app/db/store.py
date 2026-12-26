"""Postgres-backed :class:`Store` (spec Section 7).

Implements the orchestrator's persistence contract against SQLAlchemy. Writes to
``agent_events`` are inserts only — there is deliberately no update/delete path
for the audit trail.
"""

from __future__ import annotations

import math
import uuid

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, sessionmaker

from app.agents.types import BisectionOutcome, BugReport, Candidate, DuplicateMatch
from app.db.models import AgentEventRow, Bisection, Escalation, IssueEmbedding, Patch, Run
from app.orchestrator.store import AgentEvent


class SqlStore:
    """A ``Store`` backed by a SQLAlchemy session factory."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def create_run(self, report: BugReport, *, status: str = "running") -> str:
        run_id = uuid.uuid4()
        with self._session_factory() as session, session.begin():
            session.add(
                Run(
                    id=run_id,
                    repo=report.repo,
                    base_ref=report.base_ref,
                    source=report.source,
                    source_ref=report.source_ref,
                    status=status,
                )
            )
        return str(run_id)

    def set_status(self, run_id: str, status: str) -> None:
        self._update_run(run_id, status=status)

    def record_event(self, event: AgentEvent) -> None:
        # INSERT only. Never UPDATE/DELETE: agent_events is the audit trail.
        with self._session_factory() as session, session.begin():
            session.add(
                AgentEventRow(
                    run_id=uuid.UUID(event.run_id),
                    agent=event.agent,
                    phase=event.phase,
                    inputs=event.inputs,
                    outputs=event.outputs,
                    signals=event.signals,
                    model=event.model,
                    tokens=event.tokens,
                    duration_ms=event.duration_ms,
                )
            )

    def set_triage(self, run_id: str, severity: str, component: str) -> None:
        self._update_run(run_id, severity=severity, component=component)

    def save_bisection(self, run_id: str, outcome: BisectionOutcome) -> None:
        with self._session_factory() as session, session.begin():
            session.add(
                Bisection(
                    run_id=uuid.UUID(run_id),
                    good_ref=outcome.good_ref,
                    bad_ref=outcome.bad_ref,
                    introducing_commit=outcome.introducing_commit,
                    skip_ratio=outcome.skip_ratio,
                    conclusive=outcome.conclusive,
                )
            )

    def save_patch(self, run_id: str, candidate: Candidate) -> None:
        with self._session_factory() as session, session.begin():
            session.add(
                Patch(
                    run_id=uuid.UUID(run_id),
                    kind=candidate.kind,
                    diff=candidate.diff,
                    files_touched=candidate.files_touched,
                    lines_touched=candidate.lines_touched,
                    suite_passed=candidate.suite_passed,
                    repro_passed=candidate.repro_passed,
                    regression_free=candidate.regression_free,
                    selected=candidate.selected,
                )
            )

    def save_escalation(self, run_id: str, reason: str, report: dict[str, object]) -> None:
        with self._session_factory() as session, session.begin():
            session.add(Escalation(run_id=uuid.UUID(run_id), reason=reason, report=report))

    def finish_run(self, run_id: str, status: str, confidence: float | None) -> None:
        self._update_run(run_id, status=status, confidence=confidence)

    def _update_run(self, run_id: str, **values: object) -> None:
        with self._session_factory() as session, session.begin():
            session.execute(update(Run).where(Run.id == uuid.UUID(run_id)).values(**values))

    # -- read accessors (used by the HTTP surface) --------------------------

    def get_run(self, run_id: str) -> dict[str, object] | None:
        try:
            uid = uuid.UUID(run_id)
        except ValueError:
            return None
        with self._session_factory() as session:
            run = session.get(Run, uid)
            if run is None:
                return None
            return {
                "repo": run.repo,
                "base_ref": run.base_ref,
                "source": run.source,
                "source_ref": run.source_ref,
                "severity": run.severity,
                "component": run.component,
                "status": run.status,
                "confidence": float(run.confidence) if run.confidence is not None else None,
            }

    def get_escalation(self, run_id: str) -> tuple[str, dict[str, object]] | None:
        try:
            uid = uuid.UUID(run_id)
        except ValueError:
            return None
        with self._session_factory() as session:
            row = (
                session.query(Escalation)
                .filter(Escalation.run_id == uid)
                .order_by(Escalation.created_at.desc())
                .first()
            )
            if row is None:
                return None
            return row.reason, row.report

    def list_events(self, run_id: str) -> list[dict[str, object]]:
        try:
            uid = uuid.UUID(run_id)
        except ValueError:
            return []
        with self._session_factory() as session:
            rows = (
                session.query(AgentEventRow)
                .filter(AgentEventRow.run_id == uid)
                .order_by(AgentEventRow.id.asc())
                .all()
            )
            return [
                {
                    "id": row.id,
                    "run_id": str(row.run_id),
                    "agent": row.agent,
                    "phase": row.phase,
                    "inputs": row.inputs or {},
                    "outputs": row.outputs or {},
                    "signals": row.signals or {},
                    "model": row.model,
                    "tokens": row.tokens,
                    "duration_ms": row.duration_ms,
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                }
                for row in rows
            ]

    # -- pgvector issue similarity index (used by PgVectorDuplicateFinder) --

    def search_similar(
        self,
        repo: str,
        embedding: list[float],
        *,
        top_k: int = 5,
        exclude_issue_ref: str | None = None,
    ) -> list[DuplicateMatch]:
        distance_col = IssueEmbedding.embedding.cosine_distance(embedding).label("distance")
        stmt = select(IssueEmbedding.issue_ref, distance_col).where(IssueEmbedding.repo == repo)
        if exclude_issue_ref is not None:
            stmt = stmt.where(IssueEmbedding.issue_ref != exclude_issue_ref)
        stmt = stmt.order_by(distance_col.asc()).limit(top_k)
        with self._session_factory() as session:
            rows = session.execute(stmt).all()
        matches: list[DuplicateMatch] = []
        for issue_ref, distance in rows:
            if distance is None:
                continue
            dist_f = float(distance)
            if not math.isfinite(dist_f):
                continue
            matches.append(
                DuplicateMatch(
                    issue_ref=str(issue_ref),
                    score=max(0.0, min(1.0, 1.0 - dist_f)),
                )
            )
        return matches

    def upsert_issue_embedding(
        self, repo: str, issue_ref: str, title: str, embedding: list[float]
    ) -> None:
        stmt = (
            pg_insert(IssueEmbedding)
            .values(
                id=uuid.uuid4(),
                repo=repo,
                issue_ref=issue_ref,
                title=title,
                embedding=embedding,
            )
            .on_conflict_do_update(
                constraint="uq_issue_embeddings_repo_ref",
                set_={"title": title, "embedding": embedding},
            )
        )
        with self._session_factory() as session, session.begin():
            session.execute(stmt)
