"""Unit tests for the GitHub Draft PR publisher (safety rail #2)."""

from __future__ import annotations

import base64
import json

import httpx
import pytest
from app.agents.types import BugReport, Candidate
from app.orchestrator.composition import _publisher
from app.vcs.publisher import GitHubDraftPRPublisher, LocalDraftPRPublisher

SAMPLE_DIFF = (
    "diff --git a/src/mod.py b/src/mod.py\n"
    "--- a/src/mod.py\n"
    "+++ b/src/mod.py\n"
    "@@ -1,2 +1,2 @@\n"
    " def first(items):\n"
    "-    return items[0]\n"
    "+    return items[0] if items else None\n"
)


def test_github_draft_pr_publisher_creates_branch_commit_and_draft_pr() -> None:
    requests_seen: list[tuple[str, str, dict[str, object] | None]] = []
    base_content = base64.b64encode(b"def first(items):\n    return items[0]\n").decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        requests_seen.append((request.method, request.url.path, body))
        path = request.url.path
        if request.method == "GET" and path == "/repos/octo/repo/git/ref/heads/main":
            return httpx.Response(200, json={"object": {"sha": "basecommit123"}})
        if request.method == "GET" and path == "/repos/octo/repo/git/commits/basecommit123":
            return httpx.Response(
                200, json={"sha": "basecommit123", "tree": {"sha": "basetree123"}}
            )
        if request.method == "GET" and path == "/repos/octo/repo/contents/src/mod.py":
            return httpx.Response(200, json={"content": base_content, "encoding": "base64"})
        if request.method == "POST" and path == "/repos/octo/repo/git/blobs":
            return httpx.Response(201, json={"sha": "newblob456"})
        if request.method == "POST" and path == "/repos/octo/repo/git/trees":
            return httpx.Response(201, json={"sha": "newtree789"})
        if request.method == "POST" and path == "/repos/octo/repo/git/commits":
            return httpx.Response(201, json={"sha": "newcommit999"})
        if request.method == "POST" and path == "/repos/octo/repo/git/refs":
            assert isinstance(body, dict)
            return httpx.Response(201, json={"ref": body["ref"]})
        if request.method == "POST" and path == "/repos/octo/repo/pulls":
            return httpx.Response(
                201,
                json={
                    "number": 101,
                    "html_url": "https://github.com/octo/repo/pull/101",
                    "draft": True,
                },
            )
        return httpx.Response(404, json={"message": f"unhandled {request.method} {path}"})

    pub = GitHubDraftPRPublisher(
        token="ghp_test_secret",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    report = BugReport(
        repo="octo/repo",
        base_ref="main",
        source="github_issue",
        source_ref="#42",
        title="IndexError on empty list",
    )
    cand = Candidate(kind="selected", diff=SAMPLE_DIFF, files_touched=1, lines_touched=2)
    draft = pub.open_draft(report, cand)

    assert draft.draft is True
    assert draft.pushed is True
    assert draft.head_branch == "triage/fix-42"
    assert draft.base_branch == "main"
    assert draft.pr_number == 101
    assert draft.url == "https://github.com/octo/repo/pull/101"

    # Safety rail #2: verify blob content patched cleanly, branch is non-default, draft=True.
    blob_req = next(b for m, p, b in requests_seen if m == "POST" and p.endswith("/git/blobs"))
    assert blob_req is not None
    assert "return items[0] if items else None" in str(blob_req["content"])

    ref_req = next(b for m, p, b in requests_seen if m == "POST" and p.endswith("/git/refs"))
    assert ref_req is not None
    assert ref_req["ref"] == "refs/heads/triage/fix-42"

    pr_req = next(b for m, p, b in requests_seen if m == "POST" and p.endswith("/pulls"))
    assert pr_req is not None
    assert pr_req["draft"] is True
    assert pr_req["head"] == "triage/fix-42"
    assert pr_req["base"] == "main"


def test_composition_selects_publisher_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert isinstance(_publisher(), LocalDraftPRPublisher)

    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret")
    assert isinstance(_publisher(), GitHubDraftPRPublisher)


def test_github_publisher_rejects_traversal_repo_and_parses_sql_dash_deletions() -> None:
    from app.vcs.publisher import _apply_hunks_to_text, _parse_unified_diff

    pub = GitHubDraftPRPublisher(token="ghp_secret")
    bad_report = BugReport(repo="../evil/repo", base_ref="main", source="manual", title="x")
    cand = Candidate(kind="selected", diff=SAMPLE_DIFF, files_touched=1, lines_touched=2)
    with pytest.raises(ValueError, match="Invalid GitHub repo"):
        pub.open_draft(bad_report, cand)

    sql_diff = (
        "diff --git a/query.sql b/query.sql\n"
        "--- a/query.sql\n"
        "+++ b/query.sql\n"
        "@@ -1,3 +1,3 @@\n"
        " SELECT 1;\n"
        "--- old sql comment\n"
        "+-- new sql comment\n"
        " SELECT 2;\n"
    )
    patches = _parse_unified_diff(sql_diff)
    assert len(patches) == 1
    out = _apply_hunks_to_text("SELECT 1;\n-- old sql comment\nSELECT 2;\n", patches[0].hunks)
    assert out == "SELECT 1;\n-- new sql comment\nSELECT 2;\n"
