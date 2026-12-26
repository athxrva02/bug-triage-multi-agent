"""add unique constraint on issue_embeddings(repo, issue_ref)

Deduplicates any existing rows by keeping the most recent row per (repo, issue_ref)
and adds ``uq_issue_embeddings_repo_ref`` so concurrent pgvector upserts are atomic.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-26
"""

from __future__ import annotations

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        DELETE FROM issue_embeddings a
        USING issue_embeddings b
        WHERE a.repo = b.repo
          AND a.issue_ref = b.issue_ref
          AND (a.created_at < b.created_at OR (a.created_at = b.created_at AND a.id < b.id))
        """
    )
    op.create_unique_constraint(
        "uq_issue_embeddings_repo_ref",
        "issue_embeddings",
        ["repo", "issue_ref"],
    )


def downgrade() -> None:
    op.drop_constraint("uq_issue_embeddings_repo_ref", "issue_embeddings", type_="unique")
