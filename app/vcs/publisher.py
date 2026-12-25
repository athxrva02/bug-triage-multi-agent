"""Draft pull-request handoff (spec Section 10; safety rail #2).

DRAFT PRs ONLY, human-gated. Implementations must never merge, write to a default
branch, force-push, close issues, or change repo settings/permissions. The
publisher's whole job is to package a candidate patch into a *draft* PR for a
human reviewer.

- ``LocalDraftPRPublisher``: builds the draft-PR object locally without pushing
  (dev + default when ``GITHUB_TOKEN`` is unset).
- ``GitHubDraftPRPublisher``: creates a ``triage/fix-<issue>`` branch via the
  GitHub Git Data API, commits the patched blobs (never force-pushing, never
  targeting default branches), and opens a **Draft** PR (``draft=True``).
"""

from __future__ import annotations

import base64
import re
import uuid
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Protocol, runtime_checkable
from urllib.parse import quote

import httpx
from pydantic import BaseModel

from app.agents.types import BugReport, Candidate

_DEFAULT_API_BASE = "https://api.github.com"
_PROTECTED_BRANCHES = frozenset({"main", "master", "develop", "production", "release"})
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_BRANCH_SAFE_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_UNSAFE_REF_CHARS = re.compile(r"[\s?#\\]|[\x00-\x1f\x7f]")


class DraftPR(BaseModel):
    repo: str
    title: str
    body: str
    head_branch: str
    base_branch: str
    diff: str
    draft: bool = True
    pushed: bool = False
    url: str | None = None
    pr_number: int | None = None


@runtime_checkable
class PullRequestPublisher(Protocol):
    def open_draft(self, report: BugReport, patch: Candidate) -> DraftPR:
        """Package a candidate into a draft PR. Never merges or pushes to default."""
        ...


def _validate_repo(repo: str) -> str:
    if not _REPO_RE.match(repo):
        raise ValueError(f"Invalid GitHub repo identifier: {repo!r}")
    owner, name = repo.split("/", 1)
    if owner in (".", "..") or name in (".", ".."):
        raise ValueError(f"Invalid GitHub repo identifier: {repo!r}")
    return repo


def _validate_ref(ref: str) -> str:
    if not ref or ".." in ref or _UNSAFE_REF_CHARS.search(ref):
        raise ValueError(f"Invalid git ref: {ref!r}")
    return ref


def _validate_repo_file_path(path: str) -> str:
    cleaned = path.strip().strip('"')
    if not cleaned or cleaned.startswith("/") or "?" in cleaned or "#" in cleaned:
        raise ValueError(f"Unsafe repository path in diff: {path!r}")
    normalized = PurePosixPath(cleaned).as_posix()
    parts = PurePosixPath(normalized).parts
    if not parts or any(p in ("..", ".git") for p in parts):
        raise ValueError(f"Unsafe repository path in diff: {path!r}")
    return normalized


def _branch_name(report: BugReport) -> str:
    raw = (report.source_ref or "report").lstrip("#")
    safe = _BRANCH_SAFE_RE.sub("-", raw).strip("-.") or "report"
    branch = f"triage/fix-{safe}"
    if branch in _PROTECTED_BRANCHES or branch == report.base_ref:
        raise ValueError(f"Refusing to push to protected or base branch: {branch!r}")
    return branch


def _pr_body(report: BugReport, patch: Candidate) -> str:
    source = report.source_ref or "report"
    return (
        f"Automated draft fix for {report.repo} ({report.source}:{source}).\n\n"
        f"Strategy: {patch.kind}. Files touched: {patch.files_touched}, "
        f"lines: {patch.lines_touched}.\n\n"
        "This is a DRAFT for human review. Do not merge without verification."
    )


class LocalDraftPRPublisher:
    """Builds the draft-PR object locally without pushing (dev + Phase 2 accept)."""

    def open_draft(self, report: BugReport, patch: Candidate) -> DraftPR:
        return DraftPR(
            repo=report.repo,
            title=f"Draft fix: {report.title}",
            body=_pr_body(report, patch),
            head_branch=_branch_name(report),
            base_branch=report.base_ref,
            diff=patch.diff,
            draft=True,
            pushed=False,
        )


@dataclass(frozen=True)
class _FilePatch:
    old_path: str | None  # None for newly created file
    new_path: str | None  # None for deleted file
    hunks: list[tuple[int, list[str]]]  # (old_start_1based, hunk_lines)


def _strip_diff_prefix(raw_header: str, prefix: str) -> str | None:
    raw = raw_header.strip().split("\t", 1)[0].strip().strip('"')
    if not raw or raw == "/dev/null":
        return None
    if raw.startswith(prefix) and len(raw) > len(prefix):
        raw = raw[len(prefix) :]
    return raw or None


def _parse_unified_diff(diff: str) -> list[_FilePatch]:
    """Parse a unified diff into per-file hunk lists, tracking exact hunk line counts."""
    lines = diff.splitlines()
    patches: list[_FilePatch] = []
    i = 0
    n = len(lines)

    while i < n:
        if lines[i].startswith("--- "):
            old_path = _strip_diff_prefix(lines[i][4:], "a/")
            i += 1
            if i >= n or not lines[i].startswith("+++ "):
                continue
            new_path = _strip_diff_prefix(lines[i][4:], "b/")
            i += 1
            hunks: list[tuple[int, list[str]]] = []
            while i < n and not lines[i].startswith(("diff --git", "--- ")):
                m = _HUNK_HEADER_RE.match(lines[i])
                if m:
                    old_start = int(m.group(1))
                    old_rem = int(m.group(2)) if m.group(2) is not None else 1
                    new_rem = int(m.group(4)) if m.group(4) is not None else 1
                    i += 1
                    hunk_lines: list[str] = []
                    while i < n and (old_rem > 0 or new_rem > 0):
                        line = lines[i]
                        if line.startswith(" "):
                            hunk_lines.append(line)
                            old_rem -= 1
                            new_rem -= 1
                            i += 1
                        elif line.startswith("-"):
                            hunk_lines.append(line)
                            old_rem -= 1
                            i += 1
                        elif line.startswith("+"):
                            hunk_lines.append(line)
                            new_rem -= 1
                            i += 1
                        elif line.startswith("\\"):
                            # "\ No newline at end of file"
                            i += 1
                        else:
                            break
                    hunks.append((old_start, hunk_lines))
                else:
                    i += 1
            patches.append(_FilePatch(old_path=old_path, new_path=new_path, hunks=hunks))
        else:
            i += 1
    return patches


def _apply_hunks_to_text(base_text: str, hunks: list[tuple[int, list[str]]]) -> str:
    """Apply parsed unified-diff hunks to ``base_text`` cleanly in memory."""
    trailing_nl = base_text.endswith("\n") or base_text == ""
    lines = base_text.splitlines()
    offset = 0

    for old_start, hunk_lines in hunks:
        idx = max(0, old_start - 1 + offset)
        expected_old = [hl[1:] for hl in hunk_lines if hl[0] in (" ", "-")]
        replacement = [hl[1:] for hl in hunk_lines if hl[0] in (" ", "+")]

        # Allow small line-number drift by searching near ``idx`` if needed.
        if expected_old and lines[idx : idx + len(expected_old)] != expected_old:
            found = None
            for delta in range(-15, 16):
                cand = idx + delta
                if (
                    0 <= cand <= len(lines) - len(expected_old)
                    and lines[cand : cand + len(expected_old)] == expected_old
                ):
                    found = cand
                    break
            if found is None:
                raise ValueError(f"Unified diff hunk at line {old_start} did not match base file")
            idx = found

        lines[idx : idx + len(expected_old)] = replacement
        offset += len(replacement) - len(expected_old)

    out = "\n".join(lines)
    if trailing_nl and out:
        out += "\n"
    return out


class GitHubDraftPRPublisher:
    """Publishes a candidate patch as a human-gated GitHub **Draft** Pull Request.

    Safety rail #2:
    - Never writes to ``base_branch`` or protected branches (``main``/``master``).
    - Never force-pushes.
    - Always sets ``draft=True`` on the created PR and never merges.
    """

    def __init__(
        self,
        *,
        token: str,
        api_base: str = _DEFAULT_API_BASE,
        client: httpx.Client | None = None,
        timeout: float = 60.0,
    ) -> None:
        if not token:
            raise ValueError("GitHubDraftPRPublisher requires a non-empty token")
        self._token = token
        self._api_base = api_base.rstrip("/")
        self._client = client or httpx.Client(timeout=timeout)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def open_draft(self, report: BugReport, patch: Candidate) -> DraftPR:
        repo = _validate_repo(report.repo)
        base_branch = _validate_ref(report.base_ref)
        head_branch = _branch_name(report)
        if head_branch == base_branch or head_branch in _PROTECTED_BRANCHES:
            raise ValueError(f"Unsafe head branch: {head_branch!r}")

        # Verify base_branch is a real branch BEFORE creating any remote objects.
        base_sha = self._resolve_branch_sha(repo, base_branch)
        base_tree_sha = self._get_commit_tree(repo, base_sha)

        file_patches = _parse_unified_diff(patch.diff)
        if not file_patches:
            raise ValueError("Cannot open GitHub draft PR with an empty or unparseable diff")

        tree_entries: list[dict[str, Any]] = []
        for fp in file_patches:
            old_path = _validate_repo_file_path(fp.old_path) if fp.old_path is not None else None
            new_path = _validate_repo_file_path(fp.new_path) if fp.new_path is not None else None

            if new_path is None and old_path is not None:
                tree_entries.append(
                    {"path": old_path, "mode": "100644", "type": "blob", "sha": None}
                )
                continue

            assert new_path is not None
            if old_path is not None and old_path != new_path:
                # Rename: remove the old path in the new tree as well.
                tree_entries.append(
                    {"path": old_path, "mode": "100644", "type": "blob", "sha": None}
                )

            base_text = "" if old_path is None else self._fetch_file_text(repo, old_path, base_sha)
            updated_text = _apply_hunks_to_text(base_text, fp.hunks)
            blob_sha = self._create_blob(repo, updated_text)
            tree_entries.append(
                {"path": new_path, "mode": "100644", "type": "blob", "sha": blob_sha}
            )

        new_tree_sha = self._create_tree(repo, base_tree_sha, tree_entries)
        commit_title = f"Draft fix: {report.title}"
        commit_sha = self._create_commit(repo, commit_title, new_tree_sha, base_sha)
        head_branch = self._create_branch_ref(repo, head_branch, commit_sha)

        body = _pr_body(report, patch)
        pr_resp = self._client.post(
            f"{self._api_base}/repos/{repo}/pulls",
            headers=self._headers(),
            json={
                "title": commit_title,
                "body": body,
                "head": head_branch,
                "base": base_branch,
                "draft": True,  # hardcoded: safety rail #2
            },
        )
        pr_resp.raise_for_status()
        pr_data = pr_resp.json()

        return DraftPR(
            repo=repo,
            title=commit_title,
            body=body,
            head_branch=head_branch,
            base_branch=base_branch,
            diff=patch.diff,
            draft=True,
            pushed=True,
            url=str(pr_data.get("html_url") or "") or None,
            pr_number=int(pr_data["number"]) if pr_data.get("number") is not None else None,
        )

    def _resolve_branch_sha(self, repo: str, base_branch: str) -> str:
        quoted = quote(base_branch, safe="/")
        ref_resp = self._client.get(
            f"{self._api_base}/repos/{repo}/git/ref/heads/{quoted}",
            headers=self._headers(),
        )
        ref_resp.raise_for_status()
        return str(ref_resp.json()["object"]["sha"])

    def _get_commit_tree(self, repo: str, commit_sha: str) -> str:
        quoted_sha = quote(commit_sha, safe="")
        resp = self._client.get(
            f"{self._api_base}/repos/{repo}/git/commits/{quoted_sha}",
            headers=self._headers(),
        )
        resp.raise_for_status()
        return str(resp.json()["tree"]["sha"])

    def _fetch_file_text(self, repo: str, path: str, ref: str) -> str:
        quoted_path = quote(path, safe="/")
        resp = self._client.get(
            f"{self._api_base}/repos/{repo}/contents/{quoted_path}",
            params={"ref": ref},
            headers=self._headers(),
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict) or data.get("encoding") != "base64":
            raise ValueError(f"GitHub Contents API did not return base64 file content for {path!r}")
        raw = base64.b64decode(str(data.get("content") or ""))
        return raw.decode("utf-8", "replace")

    def _create_blob(self, repo: str, content: str) -> str:
        resp = self._client.post(
            f"{self._api_base}/repos/{repo}/git/blobs",
            headers=self._headers(),
            json={"content": content, "encoding": "utf-8"},
        )
        resp.raise_for_status()
        return str(resp.json()["sha"])

    def _create_tree(self, repo: str, base_tree_sha: str, entries: list[dict[str, Any]]) -> str:
        resp = self._client.post(
            f"{self._api_base}/repos/{repo}/git/trees",
            headers=self._headers(),
            json={"base_tree": base_tree_sha, "tree": entries},
        )
        resp.raise_for_status()
        return str(resp.json()["sha"])

    def _create_commit(self, repo: str, message: str, tree_sha: str, parent_sha: str) -> str:
        resp = self._client.post(
            f"{self._api_base}/repos/{repo}/git/commits",
            headers=self._headers(),
            json={"message": message, "tree": tree_sha, "parents": [parent_sha]},
        )
        resp.raise_for_status()
        return str(resp.json()["sha"])

    def _create_branch_ref(self, repo: str, branch: str, sha: str) -> str:
        # POST /git/refs creates a new branch without ever force-updating existing refs.
        # On 422 (already exists from an earlier attempt), append a unique suffix.
        candidate = branch
        for attempt in range(2):
            resp = self._client.post(
                f"{self._api_base}/repos/{repo}/git/refs",
                headers=self._headers(),
                json={"ref": f"refs/heads/{candidate}", "sha": sha},
            )
            if resp.status_code == 422 and attempt == 0:
                candidate = f"{branch}-{uuid.uuid4().hex[:6]}"
                continue
            resp.raise_for_status()
            return candidate
        raise RuntimeError(f"Failed to create branch ref for {branch!r}")  # pragma: no cover
