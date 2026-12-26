"""Fix agents (spec Phases 2 and 3; upgraded to code-aware iterative repair).

- ``RevertFixAgent`` (Phase 2): the SapFix full-revert trivial strategy — revert
  the suspected introducing commit and use its diff as the candidate patch.
- ``LLMFixAgent`` (Phase 3+): reads localized source files + bisection diffs
  from the sandbox, prompts for structured ``SEARCH``/``REPLACE`` edits (with
  unified-diff fallback), fails fast on the repro before running the full test
  suite, resets cleanly with ``git clean -fd``, and iterates with error feedback
  for up to ``max_repair_turns``.

Both run git / untrusted generated patches; all execution goes through the
Sandbox.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from app.agents.types import (
    BisectionOutcome,
    BugReport,
    Candidate,
    Localization,
    Repro,
)
from app.providers.base import Message
from app.providers.client import LLMClient
from app.sandbox.interface import Sandbox
from app.sandbox.profiles import ExecutionProfile, profile_for

_GIT_TIMEOUT = 120
_REPRO_TIMEOUT = 120
_SUITE_TIMEOUT = 600
_PATCH_PATH = "candidate.patch"
_MAX_LOCALIZED_FILES = 5
_FEEDBACK_TAIL_CHARS = 2_000
_PERSISTENT_SANDBOX_FILES = ("bisect.sh", "bisect_log.txt")

_PY_TRACE_RE = re.compile(r'File "([^"]+)", line (\d+)')
_PYTEST_TRACE_RE = re.compile(r"(?:^|\s)([\w./-]+\.py):(\d+):")
_JAVA_TRACE_RE = re.compile(r"at ([\w.$]+)\.[\w$<>]+\(([\w]+\.java):(\d+)\)")
_BACKTICK_SYM_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_.]{2,60})`")
_SNAKE_SYM_RE = re.compile(r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b")
_CAMEL_SYM_RE = re.compile(r"\b([A-Z][a-z0-9]+[A-Z][A-Za-z0-9]+)\b")
_NOISE_SYMS = frozenset(
    {
        "IndexError",
        "ValueError",
        "TypeError",
        "KeyError",
        "AttributeError",
        "RuntimeError",
        "AssertionError",
        "ZeroDivisionError",
        "FileNotFoundError",
        "ImportError",
        "ModuleNotFoundError",
        "NotImplementedError",
        "test_patch",
        "repro_test",
    }
)
_FILE_HEADER_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*{0,2})FILE(?:\*{0,2})\s*:\s*(.+?)\s*$",
    re.IGNORECASE,
)
_BARE_FILE_LINE_RE = re.compile(r"^\s*(?:#{1,6}\s*)?[`*]*([\w./-]+\.[A-Za-z0-9]{1,8})[`*]*\s*$")
_HEADER_ANNOTATION_RE = re.compile(r"\s*\((?:lines\s+[^)]+|head)\)\s*$", re.IGNORECASE)
_SEARCH_START_RE = re.compile(r"^<{7}\s*SEARCH\s*$")
_SEARCH_SEP_RE = re.compile(r"^={7}\s*$")
_REPLACE_END_RE = re.compile(r"^>{7}\s*REPLACE\s*$")


class EditApplyError(ValueError):
    """Raised when a structured SEARCH/REPLACE edit cannot be applied safely."""


@dataclass(frozen=True)
class SearchReplaceBlock:
    """A single structured edit block targeting one repository file."""

    file: str
    search: str
    replace: str


def reset_workspace(sandbox: Sandbox, *, keep_files: tuple[str, ...] = ()) -> None:
    """Restore tracked files and clean untracked artifacts, preserving ``keep_files``."""
    sandbox.run(["git", "reset", "--", "."], timeout=_GIT_TIMEOUT)
    sandbox.run(["git", "checkout", "--", "."], timeout=_GIT_TIMEOUT)
    clean_cmd = ["git", "clean", "-fd"]
    seen: set[str] = set()
    for path in (*keep_files, *_PERSISTENT_SANDBOX_FILES):
        if path and path not in seen:
            seen.add(path)
            clean_cmd.extend(["-e", path])
    sandbox.run(clean_cmd, timeout=_GIT_TIMEOUT)


def is_unified_diff(text: str) -> bool:
    """Return True if ``text`` looks like a unified diff."""
    return "diff --git" in text or text.lstrip().startswith("---")


def forbidden_edit_paths(repro_filename: str) -> frozenset[str]:
    """Paths that candidate patches are never permitted to modify."""
    return frozenset({repro_filename, *_PERSISTENT_SANDBOX_FILES, _PATCH_PATH, "validation.patch"})


def modified_files_from_diff(diff: str, *, include_deleted: bool = False) -> list[str]:
    """Extract repo-relative target paths from a unified diff.

    Parses ``+++ `` headers so deleted files (``+++ /dev/null``) are excluded
    by default (preventing lint/file checks on removed paths). Set
    ``include_deleted=True`` to also include deleted ``--- `` paths for safety
    checks.
    """
    paths: list[str] = []
    seen: set[str] = set()
    for line in diff.splitlines():
        if line.startswith("+++ ") or (include_deleted and line.startswith("--- ")):
            raw = _parse_diff_header_path(line[4:])
            if raw and raw not in seen:
                seen.add(raw)
                paths.append(raw)
    return paths


def _parse_diff_header_path(raw_field: str) -> str | None:
    raw = raw_field.strip().split("\t", 1)[0].strip().strip('"')
    if not raw or raw == "/dev/null":
        return None
    if raw.startswith(("a/", "b/")) and len(raw) > 2:
        raw = raw[2:]
    return raw or None


def validate_diff_paths(diff: str, *, forbidden: frozenset[str]) -> list[str]:
    """Sanitize and validate all paths touched by a unified diff against ``forbidden``."""
    raw_paths = modified_files_from_diff(diff, include_deleted=True)
    return [_sanitize_repo_path(p, forbidden) for p in raw_paths]


class RevertFixAgent:
    """Generate a single revert candidate for the suspected introducing commit."""

    def generate_candidates(
        self,
        report: BugReport,
        repro: Repro,
        localization: Localization,
        bisection: BisectionOutcome,
        sandbox: Sandbox,
    ) -> list[Candidate]:
        target = self._target_commit(bisection, localization, sandbox)
        if target is None:
            return []

        profile = profile_for(repro.language)
        revert = sandbox.run(["git", "revert", "--no-commit", target], timeout=_GIT_TIMEOUT)
        if revert.exit_code != 0:
            sandbox.run(["git", "revert", "--abort"], timeout=_GIT_TIMEOUT)
            reset_workspace(sandbox, keep_files=(profile.repro_filename,))
            return []

        diff_result = sandbox.run(["git", "diff", "--cached"], timeout=_GIT_TIMEOUT)
        diff = diff_result.stdout
        reset_workspace(sandbox, keep_files=(profile.repro_filename,))
        if not diff.strip():
            return []

        files, lines = _blast_radius(diff)
        return [Candidate(kind="revert", diff=diff, files_touched=files, lines_touched=lines)]

    def select(self, candidates: list[Candidate], report: BugReport) -> Candidate | None:
        """Phase 2 selection is trivial: the single revert survivor, if any."""
        return candidates[0] if candidates else None

    def _target_commit(
        self, bisection: BisectionOutcome, localization: Localization, sandbox: Sandbox
    ) -> str | None:
        if bisection.conclusive and bisection.introducing_commit:
            return bisection.introducing_commit
        if localization.locations:
            top_file = localization.locations[0].file
            result = sandbox.run(
                ["git", "log", "-n", "1", "--pretty=format:%H", "--", top_file],
                timeout=_GIT_TIMEOUT,
            )
            sha = result.stdout.strip()
            return sha or None
        return None


_FIX_PROMPT = (
    "You are a software-repair assistant. Fix the reported bug with MINIMAL, "
    "targeted edits. Touch as few files and lines as possible.\n\n"
    "Emit one or more structured SEARCH/REPLACE edit blocks using this exact format:\n"
    "FILE: relative/path/to/file.py\n"
    "<<<<<<< SEARCH\n"
    "exact verbatim lines from the file\n"
    "=======\n"
    "replacement lines\n"
    ">>>>>>> REPLACE\n\n"
    "Rules:\n"
    "- Copy SEARCH lines verbatim from the provided source files with exact indentation.\n"
    "- Include enough surrounding lines so each SEARCH block matches uniquely.\n"
    "- To create a new file, leave the SEARCH section empty.\n"
    "- Never modify the reproduction test file."
)

_SELECT_PROMPT = (
    "You are a patch reviewer. Given the issue description and several candidate "
    "diffs, choose the one that best addresses the reported symptom (not merely "
    "one that makes a test pass). Respond ONLY with the integer index of the best "
    "candidate."
)


class LLMFixAgent:
    """Generate k candidate patches with code context, fail-fast repro, and repair turns.

    Runs untrusted generated patches; all application and test execution goes
    through the Sandbox.
    """

    def __init__(
        self,
        llm: LLMClient,
        selection_llm: LLMClient,
        *,
        k: int = 4,
        blast_radius_lines_cap: int = 400,
        max_repair_turns: int = 2,
        max_context_chars: int = 32_000,
        test_cmd: list[str] | None = None,
    ) -> None:
        self._llm = llm
        self._selection_llm = selection_llm
        self._k = k
        self._cap = blast_radius_lines_cap
        self._max_repair_turns = max_repair_turns
        self._max_context_chars = max_context_chars
        self._test_cmd_override = test_cmd
        self.last_feedback: str = ""

    def generate_candidates(
        self,
        report: BugReport,
        repro: Repro,
        localization: Localization,
        bisection: BisectionOutcome,
        sandbox: Sandbox,
    ) -> list[Candidate]:
        profile = profile_for(repro.language)
        test_cmd = self._test_cmd_override or profile.test_cmd
        base_messages = self._fix_messages(report, repro, localization, bisection, sandbox)

        candidates: list[Candidate] = []
        for _ in range(self._k):
            candidate = self._run_trajectory(base_messages, repro, sandbox, profile, test_cmd)
            if candidate is not None:
                candidates.append(candidate)
        return candidates

    def select(self, candidates: list[Candidate], report: BugReport) -> Candidate | None:
        """Rank against the issue description; prefer suite-passing survivors."""
        if not candidates:
            return None
        survivors = [c for c in candidates if c.suite_passed] or candidates
        chosen = (
            survivors[0]
            if len(survivors) == 1
            else survivors[self._select_index(survivors, report)]
        )
        chosen.kind = "selected"
        chosen.selected = True
        return chosen

    def _run_trajectory(
        self,
        base_messages: list[Message],
        repro: Repro,
        sandbox: Sandbox,
        profile: ExecutionProfile,
        test_cmd: list[str],
    ) -> Candidate | None:
        messages = list(base_messages)
        best: Candidate | None = None
        best_rank = (-1, -1, -1)
        keep_files = (profile.repro_filename,)

        for turn in range(1 + self._max_repair_turns):
            response_text = self._llm.complete(messages).text
            if not response_text.strip():
                break

            candidate, applied, feedback = self._evaluate_response(
                response_text, repro, sandbox, profile, test_cmd, keep_files
            )
            if feedback:
                self.last_feedback = feedback
            if candidate is not None:
                rank = (
                    int(bool(candidate.suite_passed)),
                    int(bool(candidate.repro_passed)),
                    int(applied),
                )
                if rank > best_rank:
                    best = candidate
                    best_rank = rank
                if candidate.repro_passed and candidate.suite_passed:
                    break

            if turn >= self._max_repair_turns:
                break

            messages.append(Message(role="assistant", content=response_text))
            messages.append(
                Message(
                    role="user",
                    content=(
                        f"{feedback}\n\n"
                        "The workspace has been reset to the original unpatched files. "
                        "Emit complete SEARCH/REPLACE blocks against the original files above."
                    ),
                )
            )

        return best

    def _evaluate_response(
        self,
        response_text: str,
        repro: Repro,
        sandbox: Sandbox,
        profile: ExecutionProfile,
        test_cmd: list[str],
        keep_files: tuple[str, ...],
    ) -> tuple[Candidate | None, bool, str]:
        """Apply one LLM response in a clean workspace and verify repro -> suite."""
        try:
            blocks = parse_search_replace_blocks(response_text)
        except EditApplyError as exc:
            return None, False, f"Malformed SEARCH/REPLACE block: {exc}"
        diff_fallback = "" if blocks else _extract_diff(response_text)
        if not blocks and not diff_fallback:
            return (
                None,
                False,
                "Could not parse any SEARCH/REPLACE blocks or unified diff from your response.",
            )

        forbidden = forbidden_edit_paths(profile.repro_filename)
        try:
            reset_workspace(sandbox, keep_files=keep_files)
            if blocks:
                try:
                    touched, _ = apply_search_replace_blocks(
                        blocks, sandbox, forbidden_paths=forbidden
                    )
                except EditApplyError as exc:
                    return None, False, f"Failed to apply SEARCH/REPLACE edit: {exc}"
                diff_res = sandbox.run(["git", "diff", "--", *touched], timeout=_GIT_TIMEOUT)
                diff = diff_res.stdout
            else:
                try:
                    touched_paths = validate_diff_paths(diff_fallback, forbidden=forbidden)
                except EditApplyError as exc:
                    return None, False, f"Patch rejected: {exc}"
                files, lines = _blast_radius(diff_fallback)
                if files == 0 or lines == 0 or lines > self._cap:
                    return (
                        None,
                        False,
                        f"Patch rejected: blast radius ({files} files, {lines} lines) "
                        f"exceeds cap {self._cap}.",
                    )
                apply_ok, apply_err = self._apply_unified_diff(diff_fallback, sandbox)
                if not apply_ok:
                    failed_cand = Candidate(
                        kind="llm_candidate",
                        diff=diff_fallback,
                        files_touched=files,
                        lines_touched=lines,
                        suite_passed=False,
                        repro_passed=False,
                    )
                    return failed_cand, False, f"git apply failed:\n{_tail(apply_err)}"
                # Track any newly created files so git diff includes them cleanly.
                created = _new_files_from_diff(diff_fallback, forbidden=forbidden)
                for path in created:
                    add_res = sandbox.run(["git", "add", "-N", "--", path], timeout=_GIT_TIMEOUT)
                    if add_res.exit_code != 0:
                        return None, False, f"git add -N failed for new file {path!r}"
                diff_cmd = (
                    ["git", "diff", "--", *touched_paths] if touched_paths else ["git", "diff"]
                )
                diff_res = sandbox.run(diff_cmd, timeout=_GIT_TIMEOUT)
                diff = diff_res.stdout if diff_res.stdout.strip() else diff_fallback

            files, lines = _blast_radius(diff)
            if files == 0 or lines == 0:
                return None, False, "Applied edit produced an empty diff."
            if lines > self._cap:
                return (
                    None,
                    False,
                    f"Patch rejected: {lines} changed lines exceeds cap of {self._cap}.",
                )

            repro_passed, suite_passed, regression_free, failure_detail = (
                self._verify_repro_then_suite(repro, sandbox, profile, test_cmd)
            )
            candidate = Candidate(
                kind="llm_candidate",
                diff=diff,
                files_touched=files,
                lines_touched=lines,
                suite_passed=suite_passed,
                repro_passed=repro_passed,
                regression_free=regression_free,
            )
            return candidate, True, failure_detail
        finally:
            reset_workspace(sandbox, keep_files=keep_files)

    def _apply_unified_diff(self, diff: str, sandbox: Sandbox) -> tuple[bool, str]:
        payload = diff if diff.endswith("\n") else diff + "\n"
        sandbox.write_file(_PATCH_PATH, payload.encode("utf-8"))
        try:
            applied = sandbox.run(["git", "apply", _PATCH_PATH], timeout=_GIT_TIMEOUT)
            if applied.exit_code == 0:
                return True, ""
            # Retry with relaxed hunk recount/context for minor LLM diff line-count drift.
            relaxed = sandbox.run(
                ["git", "apply", "--recount", "-C1", _PATCH_PATH], timeout=_GIT_TIMEOUT
            )
            if relaxed.exit_code == 0:
                return True, ""
            err = applied.stderr or applied.stdout or relaxed.stderr or relaxed.stdout
            return False, err
        finally:
            sandbox.run(["rm", "-f", _PATCH_PATH], timeout=_GIT_TIMEOUT)

    def _verify_repro_then_suite(
        self,
        repro: Repro,
        sandbox: Sandbox,
        profile: ExecutionProfile,
        test_cmd: list[str],
    ) -> tuple[bool, bool, bool | None, str]:
        """Fail fast: run the repro first, and run the full test suite only if repro passes."""
        if repro.script:
            sandbox.write_file(profile.repro_filename, repro.script.encode("utf-8"))
        repro_res = sandbox.run(profile.repro_cmd(profile.repro_filename), timeout=_REPRO_TIMEOUT)
        if repro_res.exit_code != 0:
            output = _tail(_combine_io(repro_res.stdout, repro_res.stderr))
            return False, False, None, f"Reproduction still fails after patch:\n{output}"

        suite_res = sandbox.run(test_cmd, timeout=_SUITE_TIMEOUT)
        if suite_res.exit_code != 0:
            output = _tail(_combine_io(suite_res.stdout, suite_res.stderr))
            return True, False, False, f"Repro passed, but test suite failed:\n{output}"

        return True, True, True, ""

    def _select_index(self, survivors: list[Candidate], report: BugReport) -> int:
        listing = "\n\n".join(f"[{i}]\n{c.diff}" for i, c in enumerate(survivors))
        messages = [
            Message(role="system", content=_SELECT_PROMPT),
            Message(
                role="user",
                content=f"Issue: {report.title}\n{report.body}\n\nCandidates:\n{listing}",
            ),
        ]
        text = self._selection_llm.complete(messages).text
        match = re.search(r"\d+", text)
        if match is None:
            return _smallest_blast_index(survivors)
        idx = int(match.group())
        return idx if 0 <= idx < len(survivors) else _smallest_blast_index(survivors)

    def _fix_messages(
        self,
        report: BugReport,
        repro: Repro,
        localization: Localization,
        bisection: BisectionOutcome,
        sandbox: Sandbox,
    ) -> list[Message]:
        context = _assemble_context(
            report=report,
            repro=repro,
            localization=localization,
            bisection=bisection,
            sandbox=sandbox,
            max_context_chars=self._max_context_chars,
        )
        return [
            Message(role="system", content=_FIX_PROMPT),
            Message(role="user", content=context),
        ]


# ---------------------------------------------------------------------------
# Context assembly helpers
# ---------------------------------------------------------------------------


def _assemble_context(
    *,
    report: BugReport,
    repro: Repro,
    localization: Localization,
    bisection: BisectionOutcome,
    sandbox: Sandbox,
    max_context_chars: int,
) -> str:
    issue_budget = min(4_000, max_context_chars // 4)
    repro_budget = min(2_000, max_context_chars // 8)
    trace_budget = min(3_000, max_context_chars // 6)
    bisect_budget = min(6_000, max_context_chars // 4)

    issue_text = _truncate_head_tail(
        f"Issue: {report.title}\n{report.body}",
        head=int(issue_budget * 0.75),
        tail=int(issue_budget * 0.25),
    )
    repro_text = _truncate_head(repro.script, repro_budget)
    trace_text = _truncate_head_tail(
        repro.stack_trace,
        head=int(trace_budget * 0.35),
        tail=int(trace_budget * 0.65),
    )

    bisect_diff = _resolve_bisection_diff(bisection, sandbox)
    bisect_section = ""
    used_bisect = 0
    if bisect_diff:
        clipped = _truncate_head(bisect_diff, bisect_budget)
        bisect_section = (
            f"\n\nIntroducing commit ({bisection.introducing_commit}):\n```diff\n{clipped}\n```"
        )
        used_bisect = len(bisect_section)

    used_prefix = len(issue_text) + len(repro_text) + len(trace_text) + used_bisect
    source_budget = max(2_000, max_context_chars - used_prefix)

    target_lines = _extract_trace_lines(repro.stack_trace, report.body)
    search_symbols = _extract_context_symbols(
        report.title, report.body, repro.stack_trace, repro.script
    )
    files_section = _read_localized_sources(
        localization,
        sandbox,
        target_lines=target_lines,
        search_symbols=search_symbols,
        budget=source_budget,
    )

    parts = [issue_text]
    if repro_text:
        parts.append(f"Reproduction script:\n```\n{repro_text}\n```")
    if trace_text:
        parts.append(f"Stack trace:\n```\n{trace_text}\n```")
    if bisect_section:
        parts.append(bisect_section.lstrip())
    parts.append(files_section)
    return "\n\n".join(parts)


def _resolve_bisection_diff(bisection: BisectionOutcome, sandbox: Sandbox) -> str:
    if not bisection.conclusive:
        return ""
    if bisection.introducing_diff:
        return bisection.introducing_diff
    if bisection.introducing_commit:
        res = sandbox.run(
            [
                "git",
                "show",
                "--stat",
                "--patch",
                "-m",
                "--first-parent",
                "-U3",
                bisection.introducing_commit,
            ],
            timeout=_GIT_TIMEOUT,
        )
        return res.stdout.strip()
    return ""


def _extract_trace_lines(*texts: str) -> dict[str, list[int]]:
    hits: dict[str, list[int]] = {}
    for text in texts:
        for path, line_str in _PY_TRACE_RE.findall(text):
            norm = _strip_workspace_prefix(path)
            hits.setdefault(norm, []).append(int(line_str))
        for path, line_str in _PYTEST_TRACE_RE.findall(text):
            norm = _strip_workspace_prefix(path)
            hits.setdefault(norm, []).append(int(line_str))
        for fqcn, java_file, line_str in _JAVA_TRACE_RE.findall(text):
            pkg = "/".join(fqcn.split(".")[:-1])
            norm = f"{pkg}/{java_file}" if pkg else java_file
            hits.setdefault(norm, []).append(int(line_str))
    return hits


def _extract_context_symbols(*texts: str, limit: int = 12) -> list[str]:
    joined = "\n".join(texts)
    raw_candidates: list[str] = []
    for tok in _BACKTICK_SYM_RE.findall(joined):
        raw_candidates.append(tok.split(".")[-1])
    raw_candidates.extend(_SNAKE_SYM_RE.findall(joined))
    raw_candidates.extend(_CAMEL_SYM_RE.findall(joined))

    seen: set[str] = set()
    out: list[str] = []
    for sym in raw_candidates:
        if (
            len(sym) < 4
            or sym in seen
            or sym in _NOISE_SYMS
            or sym.startswith(("__", "test_"))
            or sym.endswith("_test")
        ):
            continue
        seen.add(sym)
        out.append(sym)
        if len(out) >= limit:
            break
    return out


def _find_symbol_lines(path: str, text: str, symbols: list[str], *, limit: int = 4) -> list[int]:
    """Locate AST def/class or mention line numbers for bug-report symbols in a large file.

    Scores candidate lines by exact/substring definition matches and distinct
    symbol density so deep target methods (e.g. ``_batched_insert`` at line 1209)
    rank ahead of incidental early mentions.
    """
    if not symbols:
        return []
    sym_lower = [s.lower() for s in symbols]
    scored: dict[int, int] = {}

    if path.endswith(".py"):
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                    name_l = node.name.lower()
                    score = 0
                    for s in sym_lower:
                        if s == name_l:
                            score += 10
                        elif s in name_l or (len(name_l) >= 5 and name_l in s):
                            score += 5
                    if score > 0:
                        scored[node.lineno] = max(scored.get(node.lineno, 0), score)
        except SyntaxError:
            pass

    for idx, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        low = stripped.lower()
        matches = sum(1 for s in sym_lower if s in low)
        if matches > 0:
            scored[idx] = max(scored.get(idx, 0), matches * 2)

    ranked = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))
    selected: list[int] = []
    for line_no, _ in ranked:
        if any(abs(line_no - prev) < 25 for prev in selected):
            continue
        selected.append(line_no)
        if len(selected) >= limit:
            break
    return sorted(selected)


def _matching_lines(file_path: str, trace_lines: dict[str, list[int]]) -> list[int]:
    lines: list[int] = []
    norm_file = _strip_workspace_prefix(file_path)
    for trace_path, nums in trace_lines.items():
        if (
            trace_path == norm_file
            or trace_path.endswith("/" + norm_file)
            or norm_file.endswith("/" + trace_path)
        ):
            lines.extend(nums)
    return sorted(set(lines))


def _read_localized_sources(
    localization: Localization,
    sandbox: Sandbox,
    *,
    target_lines: dict[str, list[int]],
    search_symbols: list[str] | None = None,
    budget: int,
) -> str:
    locations = localization.locations[:_MAX_LOCALIZED_FILES]
    if not locations:
        return "Suspected files:\n(none)"

    remaining = budget
    sections: list[str] = []
    for i, loc in enumerate(locations):
        try:
            raw = sandbox.read_file(loc.file)
            text = raw.decode("utf-8", "replace")
        except (FileNotFoundError, OSError):
            text = ""
        if not text:
            continue

        slots_left = max(1, len(locations) - i)
        share = min(remaining, max(2_000, remaining // slots_left))
        if i < 2:
            share = min(remaining, max(share, min(10_000, remaining)))

        lines_for_file = _matching_lines(loc.file, target_lines)
        if search_symbols:
            sym_lines = _find_symbol_lines(loc.file, text, search_symbols)
            lines_for_file = sorted(set(lines_for_file + sym_lines))
        snippet = _format_source_snippet(loc.file, text, lines_for_file, share)
        sections.append(snippet)
        remaining -= len(snippet)
        if remaining <= 400:
            break

    if not sections:
        listing = "\n".join(f"- {loc.file}" for loc in localization.locations)
        return f"Suspected files:\n{listing}"
    return "Localized source files:\n\n" + "\n\n".join(sections)


def _format_source_snippet(path: str, text: str, target_lines: list[int], budget: int) -> str:
    lang = "python" if path.endswith(".py") else ("java" if path.endswith(".java") else "")
    lines = text.splitlines()
    total = len(lines)
    if len(text) <= budget:
        return f"### File: {path} (lines 1-{total} of {total})\n```{lang}\n{text}\n```"

    windows = _select_line_windows(path, text, lines, target_lines)
    rendered_chunks: list[str] = []
    used = 0
    for start, end in windows:
        start_c = max(1, start)
        end_c = min(total, end)
        chunk_body = "\n".join(lines[start_c - 1 : end_c])
        header = f"### File: {path} (lines {start_c}-{end_c} of {total})"
        block = f"{header}\n```{lang}\n{chunk_body}\n```"
        if used + len(block) > budget:
            avail = budget - used - len(header) - len(lang) - 16
            if avail > 200:
                clipped = chunk_body[:avail]
                rendered_chunks.append(f"{header}\n```{lang}\n{clipped}\n```")
            break
        rendered_chunks.append(block)
        used += len(block) + 2

    if rendered_chunks:
        return "\n\n".join(rendered_chunks)
    return f"### File: {path} (head)\n```{lang}\n{text[:budget]}\n```"


def _select_line_windows(
    path: str, text: str, lines: list[str], target_lines: list[int]
) -> list[tuple[int, int]]:
    total = len(lines)
    if not target_lines:
        return [(1, min(total, 120))]

    windows: list[tuple[int, int]] = [(1, min(total, 40))]
    if path.endswith(".py"):
        windows.extend(_python_ast_windows(text, target_lines))
    else:
        for line_no in target_lines:
            windows.append((max(1, line_no - 45), min(total, line_no + 45)))
    return _merge_windows(windows)


def _python_ast_windows(text: str, target_lines: list[int]) -> list[tuple[int, int]]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return [(max(1, ln - 40), ln + 40) for ln in target_lines]

    windows: list[tuple[int, int]] = []
    for target in target_lines:
        best_fn: tuple[int, int] | None = None
        enclosing_cls: ast.ClassDef | None = None
        for node in ast.walk(tree):
            start = getattr(node, "lineno", None)
            end = getattr(node, "end_lineno", None)
            if start is None or end is None or not (start <= target <= end):
                continue
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                if node.decorator_list:
                    start = min(start, min(d.lineno for d in node.decorator_list))
                span = (start, end)
                if best_fn is None or (end - start) < (best_fn[1] - best_fn[0]):
                    best_fn = span
            elif isinstance(node, ast.ClassDef):
                enclosing_cls = node

        if enclosing_cls is not None:
            cls_start = enclosing_cls.lineno
            windows.append((cls_start, min(cls_start + 5, enclosing_cls.end_lineno or cls_start)))
            for item in enclosing_cls.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    windows.append(
                        (item.lineno, min(item.end_lineno or item.lineno, item.lineno + 30))
                    )
                    break

        if best_fn is not None:
            fn_start, fn_end = best_fn
            if fn_end - fn_start > 120:
                windows.append((max(fn_start, target - 45), min(fn_end, target + 45)))
            else:
                windows.append((fn_start, fn_end))
        else:
            windows.append((max(1, target - 40), target + 40))
    return windows


def _merge_windows(windows: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not windows:
        return []
    ordered = sorted(windows)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 3:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


# ---------------------------------------------------------------------------
# Structured SEARCH/REPLACE parsing & 3-tier atomic application
# ---------------------------------------------------------------------------


def parse_search_replace_blocks(text: str) -> list[SearchReplaceBlock]:
    """Parse ``FILE: ...`` + ``<<<<<<< SEARCH`` / ``=======`` / ``>>>>>>> REPLACE`` blocks."""
    lines = text.splitlines()
    blocks: list[SearchReplaceBlock] = []
    current_file: str | None = None
    i = 0
    n = len(lines)

    while i < n:
        header = _FILE_HEADER_RE.match(lines[i])
        if header:
            cleaned = _HEADER_ANNOTATION_RE.sub("", header.group(1).strip()).strip()
            current_file = cleaned
            i += 1
            continue

        if _SEARCH_START_RE.match(lines[i]):
            # Check up to 3 preceding lines for a bare path header if 'FILE:' was omitted.
            for back in range(i - 1, max(-1, i - 4), -1):
                prev = lines[back].strip()
                if not prev or prev.startswith("```"):
                    continue
                if _FILE_HEADER_RE.match(prev):
                    break
                bare = _BARE_FILE_LINE_RE.match(prev)
                if bare:
                    current_file = bare.group(1).strip()
                break
            if current_file is None:
                i += 1
                continue
            i += 1
            search_lines: list[str] = []
            while i < n and not _SEARCH_SEP_RE.match(lines[i]):
                search_lines.append(lines[i])
                i += 1
            if i >= n:
                raise EditApplyError(
                    f"Truncated SEARCH/REPLACE block for {current_file!r}: missing '======='."
                )
            i += 1  # consume =======
            replace_lines: list[str] = []
            while i < n and not _REPLACE_END_RE.match(lines[i]):
                replace_lines.append(lines[i])
                i += 1
            if i >= n:
                raise EditApplyError(
                    f"Truncated SEARCH/REPLACE block for {current_file!r}: "
                    "missing '>>>>>>> REPLACE'."
                )
            i += 1  # consume >>>>>>> REPLACE
            blocks.append(
                SearchReplaceBlock(
                    file=current_file,
                    search="\n".join(search_lines),
                    replace="\n".join(replace_lines),
                )
            )
            continue

        i += 1

    return blocks


def apply_search_replace_blocks(
    blocks: list[SearchReplaceBlock],
    sandbox: Sandbox,
    *,
    forbidden_paths: frozenset[str] = frozenset(),
) -> tuple[list[str], list[str]]:
    """Atomically apply SEARCH/REPLACE blocks via Sandbox, returning (touched, created)."""
    staged: dict[str, tuple[str, bool]] = {}  # path -> (content, is_new)
    eol_map: dict[str, str] = {}
    trailing_nl_map: dict[str, bool] = {}

    for block in blocks:
        path = _sanitize_repo_path(block.file, forbidden_paths)
        if path not in staged:
            try:
                raw = sandbox.read_file(path)
                is_new = False
            except FileNotFoundError:
                raw = b""
                is_new = True
            except Exception as exc:
                if type(exc).__name__ == "NotFound":
                    raw = b""
                    is_new = True
                else:
                    raise EditApplyError(f"Could not read {path!r} from sandbox: {exc}") from exc
            text = raw.decode("utf-8", "replace")
            eol = "\r\n" if "\r\n" in text else "\n"
            eol_map[path] = eol
            trailing_nl_map[path] = text.endswith(("\n", "\r\n")) if text else True
            staged[path] = (text.replace("\r\n", "\n"), is_new)

        current_text, is_new = staged[path]
        updated = _apply_single_block(current_text, block, path=path)
        staged[path] = (updated, is_new)

    touched: list[str] = []
    created: list[str] = []
    for path, (updated_text, is_new) in staged.items():
        eol = eol_map[path]
        final_text = updated_text
        if trailing_nl_map[path] and final_text and not final_text.endswith("\n"):
            final_text += "\n"
        if eol == "\r\n":
            final_text = final_text.replace("\n", "\r\n")

        if is_new:
            parent = str(PurePosixPath(path).parent)
            if parent and parent != ".":
                sandbox.run(["mkdir", "-p", parent], timeout=_GIT_TIMEOUT)
            sandbox.write_file(path, final_text.encode("utf-8"))
            add_res = sandbox.run(["git", "add", "-N", "--", path], timeout=_GIT_TIMEOUT)
            if add_res.exit_code != 0:
                raise EditApplyError(
                    f"git add -N failed for new file {path!r}: {add_res.stderr or add_res.stdout}"
                )
            created.append(path)
        else:
            sandbox.write_file(path, final_text.encode("utf-8"))
        touched.append(path)

    return touched, created


def _new_files_from_diff(diff: str, *, forbidden: frozenset[str]) -> list[str]:
    """Identify newly created files (``--- /dev/null`` followed by ``+++ b/...``)."""
    created: list[str] = []
    saw_dev_null = False
    for line in diff.splitlines():
        if line.startswith("--- "):
            saw_dev_null = line[4:].strip().split("\t", 1)[0] == "/dev/null"
        elif line.startswith("+++ ") and saw_dev_null:
            raw = _parse_diff_header_path(line[4:])
            if raw:
                created.append(_sanitize_repo_path(raw, forbidden))
            saw_dev_null = False
        elif line.startswith("diff --git"):
            saw_dev_null = False
    return created


def _sanitize_repo_path(raw: str, forbidden: frozenset[str]) -> str:
    cleaned = raw.strip().strip("`\"'")
    cleaned = _strip_workspace_prefix(cleaned)
    if cleaned.startswith(("a/", "b/")) and len(cleaned) > 2:
        cleaned = cleaned[2:]
    if not cleaned or cleaned.startswith("/"):
        raise EditApplyError(f"Invalid target file path: {raw!r}")
    normalized = PurePosixPath(cleaned).as_posix()
    if normalized in ("", ".") or normalized.startswith("/"):
        raise EditApplyError(f"Invalid target file path: {raw!r}")
    parts = PurePosixPath(normalized).parts
    if any(part in ("..", ".git") for part in parts):
        raise EditApplyError(f"Unsafe target file path rejected: {raw!r}")
    norm_forbidden = {PurePosixPath(f).as_posix() for f in forbidden}
    if normalized in norm_forbidden:
        raise EditApplyError(f"Editing forbidden file is not allowed: {normalized!r}")
    return normalized


def _apply_single_block(content: str, block: SearchReplaceBlock, *, path: str) -> str:
    search = block.search.replace("\r\n", "\n")
    replace = block.replace.replace("\r\n", "\n")

    if not search:
        if content == "":
            return replace
        raise EditApplyError(
            f"Empty SEARCH block is only allowed for creating a new file ({path!r} already exists)."
        )

    # Tier 1: exact unique substring match.
    exact_count = content.count(search)
    if exact_count == 1:
        return content.replace(search, replace, 1)
    if exact_count > 1:
        raise EditApplyError(
            f"Ambiguous SEARCH block in {path!r} matched {exact_count} locations; "
            "include more surrounding context."
        )

    file_lines = content.split("\n")
    search_lines = search.split("\n")
    replace_lines = [] if replace == "" else replace.split("\n")

    # Tier 2: trailing-whitespace-stripped unique line match.
    norm_search = [line.rstrip() for line in search_lines]
    ws_hits = _find_line_matches(file_lines, norm_search)
    if len(ws_hits) == 1:
        idx = ws_hits[0]
        new_lines = file_lines[:idx] + replace_lines + file_lines[idx + len(search_lines) :]
        return "\n".join(new_lines)
    if len(ws_hits) > 1:
        raise EditApplyError(
            f"Ambiguous SEARCH block in {path!r} matched {len(ws_hits)} locations; "
            "include more surrounding context."
        )

    # Tier 3: uniform indentation-offset unique line match.
    indent_hits = _find_indent_shifted_matches(file_lines, search_lines)
    if len(indent_hits) == 1:
        idx, search_prefix, window_prefix = indent_hits[0]
        shifted_replace = _reindent_lines(replace_lines, search_prefix, window_prefix)
        new_lines = file_lines[:idx] + shifted_replace + file_lines[idx + len(search_lines) :]
        return "\n".join(new_lines)
    if len(indent_hits) > 1:
        raise EditApplyError(
            f"Ambiguous indent-shifted SEARCH block in {path!r} "
            f"matched {len(indent_hits)} locations."
        )

    snippet = search[:200]
    raise EditApplyError(f"SEARCH block not found in {path!r}:\n{snippet}")


def _find_line_matches(file_lines: list[str], norm_search: list[str]) -> list[int]:
    m = len(norm_search)
    if m == 0 or m > len(file_lines):
        return []
    hits: list[int] = []
    for i in range(len(file_lines) - m + 1):
        if all(file_lines[i + j].rstrip() == norm_search[j] for j in range(m)):
            hits.append(i)
    return hits


def _common_indent_prefix(lines: list[str]) -> str:
    indents = [line[: len(line) - len(line.lstrip(" \t"))] for line in lines if line.strip()]
    if not indents:
        return ""
    shortest = min(indents, key=len)
    for i, ch in enumerate(shortest):
        if any(ind[i] != ch for ind in indents):
            return shortest[:i]
    return shortest


def _dedent_prefix(lines: list[str], prefix: str) -> list[str]:
    out: list[str] = []
    n = len(prefix)
    for line in lines:
        if not line.strip():
            out.append("")
        elif n and line.startswith(prefix):
            out.append(line[n:].rstrip())
        else:
            out.append(line.rstrip())
    return out


def _find_indent_shifted_matches(
    file_lines: list[str], search_lines: list[str]
) -> list[tuple[int, str, str]]:
    m = len(search_lines)
    if m == 0 or m > len(file_lines):
        return []
    s_prefix = _common_indent_prefix(search_lines)
    s_norm = _dedent_prefix(search_lines, s_prefix)
    hits: list[tuple[int, str, str]] = []
    for i in range(len(file_lines) - m + 1):
        window = file_lines[i : i + m]
        w_prefix = _common_indent_prefix(window)
        if _dedent_prefix(window, w_prefix) == s_norm:
            hits.append((i, s_prefix, w_prefix))
    return hits


def _reindent_lines(lines: list[str], old_prefix: str, new_prefix: str) -> list[str]:
    if old_prefix == new_prefix:
        return lines
    out: list[str] = []
    n = len(old_prefix)
    for line in lines:
        if not line.strip():
            out.append("")
        elif n and line.startswith(old_prefix):
            out.append(new_prefix + line[n:])
        elif not old_prefix:
            out.append(new_prefix + line)
        else:
            out.append(line)
    return out


# ---------------------------------------------------------------------------
# General diff & text helpers
# ---------------------------------------------------------------------------


def _strip_workspace_prefix(path: str) -> str:
    for prefix in ("/workspace/", "/testbed/"):
        if path.startswith(prefix):
            return path[len(prefix) :]
    return path


def _truncate_head(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "\n... [truncated]"


def _truncate_head_tail(text: str, *, head: int, tail: int) -> str:
    if len(text) <= head + tail:
        return text
    return f"{text[:head]}\n... [truncated] ...\n{text[-tail:]}"


def _combine_io(stdout: str, stderr: str) -> str:
    parts = [p.strip() for p in (stdout, stderr) if p and p.strip()]
    return "\n".join(parts)


def _tail(text: str, limit: int = _FEEDBACK_TAIL_CHARS) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return "... [truncated]\n" + cleaned[-limit:]


def _extract_diff(text: str) -> str:
    """Pull a unified diff out of LLM output, stripping ```diff fences."""
    fence = re.search(r"```(?:diff)?\n(.*?)```", text, re.DOTALL)
    candidate = fence.group(1) if fence else text
    if not is_unified_diff(candidate):
        return ""
    return candidate if candidate.endswith("\n") else candidate + "\n"


def _smallest_blast_index(survivors: list[Candidate]) -> int:
    return min(range(len(survivors)), key=lambda i: survivors[i].lines_touched)


def _blast_radius(diff: str) -> tuple[int, int]:
    """Count files and changed lines in a unified diff (hunk +/- lines only)."""
    files = sum(1 for line in diff.splitlines() if line.startswith("diff --git"))
    if files == 0:
        files = sum(
            1 for line in diff.splitlines() if line.startswith("+++ ") and "/dev/null" not in line
        )
    lines = sum(
        1
        for line in diff.splitlines()
        if (line.startswith(("+", "-")) and not line.startswith(("+++", "---")))
    )
    return files, lines
