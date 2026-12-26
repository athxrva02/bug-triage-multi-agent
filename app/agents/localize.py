"""Localize agents (spec Sections 3, 5; Phases 2-4).

- ``HeuristicLocalizeAgent`` (Phase 2): extract candidate fault files from the
  stack trace and report, ranked by prominence.
- ``LLMLocalizeAgent`` (Phase 3+): SBFL (Ochiai) suspiciousness blended with
  bounded sandboxed repo search (``git ls-files`` + ``git grep`` + path
  verification) and LLM ranking.

Both fold a conclusive bisection introducing diff (its files) in as a strong
prior that floats to the top of the ranking.
"""

from __future__ import annotations

import json
import re
from pathlib import PurePosixPath
from typing import Protocol, runtime_checkable

from app.agents.sbfl import Spectrum, rank_suspicious
from app.agents.types import (
    BisectionOutcome,
    BugReport,
    FaultLocation,
    Localization,
    Repro,
)
from app.providers.base import Message
from app.providers.client import LLMClient
from app.sandbox.interface import Sandbox

# Matches path-like tokens ending in a source extension, e.g. src/pkg/mod.py.
_PATH_RE = re.compile(r"[\w./-]+\.(?:py|java)")
_BACKTICK_ID_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]{3,40})`")
_SNAKE_ID_RE = re.compile(r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b")
_CAMEL_ID_RE = re.compile(r"\b([A-Z][a-z0-9]+[A-Z][A-Za-z0-9]+)\b")

_GIT_TIMEOUT = 60
_MAX_TREE_CHARS = 3_000
_MAX_GREP_CHARS = 4_000
_MAX_SEARCH_SYMBOLS = 6
_SKIP_DIRS = frozenset({"docs", "doc", "vendor", "node_modules", "build", "target", ".git"})
_NOISE_IDENTIFIERS = frozenset(
    {
        "IndexError",
        "ValueError",
        "TypeError",
        "KeyError",
        "AttributeError",
        "RuntimeError",
        "AssertionError",
        "ZeroDivisionError",
        "NullPointerException",
        "IllegalArgumentException",
        "IllegalStateException",
        "IndexOutOfBoundsException",
        "FileNotFoundError",
        "ImportError",
        "ModuleNotFoundError",
    }
)


class HeuristicLocalizeAgent:
    """Rank fault files from stack-trace/report text, with a bisection prior."""

    def localize(
        self,
        report: BugReport,
        repro: Repro,
        bisection: BisectionOutcome,
        sandbox: Sandbox,
        *,
        introducing_files: list[str] | None = None,
    ) -> Localization:
        # Order matters: stack trace first (most specific), then report body.
        ranked = _ordered_unique(
            _PATH_RE.findall(repro.stack_trace) + _PATH_RE.findall(report.body)
        )

        prior = introducing_files if (bisection.conclusive and introducing_files) else []
        prior = _ordered_unique(prior)

        locations: list[FaultLocation] = []
        # Bisection-implicated files are the strongest prior: score them highest.
        for i, path in enumerate(prior):
            locations.append(FaultLocation(file=path, symbol=None, score=1.0 - i * 0.01))
        # Then stack-trace/report files, below any prior, decaying by rank.
        base = 0.9 if prior else 1.0
        for i, path in enumerate(p for p in ranked if p not in prior):
            locations.append(FaultLocation(file=path, symbol=None, score=base - i * 0.05))

        return Localization(locations=locations)


def _ordered_unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


@runtime_checkable
class CoverageCollector(Protocol):
    def collect(self, sandbox: Sandbox) -> Spectrum | None:
        """Gather a failing/passing coverage spectrum, or None if unavailable.

        Runs the suite with per-test coverage in the sandbox; only ever executes
        repo code via the Sandbox.
        """
        ...


class NullCoverageCollector:
    """No spectrum (SBFL disabled). Localization falls back to LLM + prior.

    A real per-test coverage collector (Python ``coverage`` contexts / Java
    JaCoCo, sandboxed) implements the same seam; the Ochiai math is already in
    ``app.agents.sbfl`` and ranks the spectrum once one is wired in.
    """

    def collect(self, sandbox: Sandbox) -> Spectrum | None:
        return None


_CODE_SEARCH_PROMPT = (
    "You are a fault-localization assistant. Given a bug report, stack trace, "
    "repository file tree, and code-search matches, rank the REAL repository "
    "source files most likely to contain the fault. Only return paths that exist "
    "in the repository. "
    'Respond ONLY with JSON: {"files": ["path/one.py", ...]}, most likely first.'
)

# Weights blending the three localization signals. The bisection prior strictly
# dominates: its weight exceeds the largest possible SBFL + LLM sum (0.6 + 0.4).
_W_PRIOR = 2.0
_W_SBFL = 0.6
_W_LLM = 0.4


class LLMLocalizeAgent:
    """SBFL suspiciousness + repo-aware LLM code-search, with a bisection prior on top."""

    def __init__(
        self,
        llm: LLMClient,
        coverage_collector: CoverageCollector,
        *,
        max_locations: int = 10,
    ) -> None:
        self._llm = llm
        self._coverage = coverage_collector
        self._max_locations = max_locations

    def localize(
        self,
        report: BugReport,
        repro: Repro,
        bisection: BisectionOutcome,
        sandbox: Sandbox,
        *,
        introducing_files: list[str] | None = None,
    ) -> Localization:
        scores: dict[str, float] = {}
        top_symbols: dict[str, str] = {}

        repo_files = self._list_repo_files(sandbox)

        # 1. Spectrum-based fault localization, aggregated by MAX per file so
        # multi-line modules never exceed _W_SBFL and drown out _W_PRIOR.
        spectrum = self._coverage.collect(sandbox)
        if spectrum is not None:
            sbfl_by_file: dict[str, float] = {}
            for element, score in rank_suspicious(spectrum):
                raw_path, sep, line_no = element.partition(":")
                path = _resolve_repo_path(raw_path, repo_files) or raw_path
                if path not in sbfl_by_file or score > sbfl_by_file[path]:
                    sbfl_by_file[path] = score
                    if sep and line_no.isdigit():
                        top_symbols[path] = f"line {line_no}"
            for path, best_score in sbfl_by_file.items():
                scores[path] = scores.get(path, 0.0) + _W_SBFL * best_score

        # 2. Bounded sandboxed code search + LLM ranking over verified repo files.
        llm_files = self._llm_code_search(report, repro, sandbox, repo_files)
        n = max(len(llm_files), 1)
        for i, path in enumerate(llm_files):
            scores[path] = scores.get(path, 0.0) + _W_LLM * (1.0 - i / n)

        # 3. Bisection introducing diff as a strong prior (floats to the top).
        prior_files = (
            introducing_files if introducing_files is not None else bisection.introducing_files
        )
        prior = prior_files if (bisection.conclusive and prior_files) else []
        for raw_path in _ordered_unique(prior):
            path = _resolve_repo_path(raw_path, repo_files) or raw_path
            scores[path] = scores.get(path, 0.0) + _W_PRIOR

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        locations = [
            FaultLocation(file=path, symbol=top_symbols.get(path), score=score)
            for path, score in ranked[: self._max_locations]
        ]
        return Localization(locations=locations)

    def _list_repo_files(self, sandbox: Sandbox) -> set[str]:
        res = sandbox.run(["git", "ls-files"], timeout=_GIT_TIMEOUT)
        return {line.strip() for line in res.stdout.splitlines() if line.strip()}

    def _grep_symbols(self, symbols: list[str], sandbox: Sandbox) -> str:
        if not symbols:
            return ""
        cmd = ["git", "grep", "-n", "-I", "--max-count=8"]
        for sym in symbols:
            cmd.extend(["-e", sym])
        cmd.extend(["--", "*.py", "*.java"])
        res = sandbox.run(cmd, timeout=_GIT_TIMEOUT)
        if res.exit_code != 0 or not res.stdout.strip():
            return ""
        lines = res.stdout.strip().splitlines()
        # Put production source matches ahead of test files so large test suites
        # never crowd out the target module inside the grep budget.
        prod_lines = [ln for ln in lines if not _is_test_path(ln.split(":", 1)[0])]
        test_lines = [ln for ln in lines if _is_test_path(ln.split(":", 1)[0])]
        ordered = prod_lines + test_lines
        text = "\n".join(ordered)
        if len(text) > _MAX_GREP_CHARS:
            return text[:_MAX_GREP_CHARS] + "\n... [truncated]"
        return text

    def _llm_code_search(
        self,
        report: BugReport,
        repro: Repro,
        sandbox: Sandbox,
        repo_files: set[str],
    ) -> list[str]:
        verified_trace_paths = _verified_paths_from_text(
            repro.stack_trace + "\n" + report.body, repo_files
        )
        symbols = _extract_search_symbols(report.title, report.body, repro.stack_trace)
        grep_hits = self._grep_symbols(symbols, sandbox) if repo_files else ""
        tree_summary = _format_repo_tree(repo_files, symbols=symbols)

        sections = [
            f"Repo: {report.repo}\nTitle: {report.title}\nReport:\n{report.body}",
            f"Stack trace:\n{repro.stack_trace}",
        ]
        if verified_trace_paths:
            sections.append(
                "Verified files mentioned in stack trace / report:\n"
                + "\n".join(f"- {p}" for p in verified_trace_paths)
            )
        if grep_hits:
            sections.append(f"Repository symbol search matches (git grep):\n{grep_hits}")
        if tree_summary:
            sections.append(f"Repository source files:\n{tree_summary}")

        messages = [
            Message(role="system", content=_CODE_SEARCH_PROMPT),
            Message(role="user", content="\n\n".join(sections)),
        ]
        text = self._llm.complete(messages).text
        parsed = _parse_files(text)
        if not repo_files:
            return parsed

        verified: list[str] = []
        for candidate in parsed:
            resolved = _resolve_repo_path(candidate, repo_files)
            if resolved is not None:
                verified.append(resolved)
        # Ensure verified stack-trace files are still considered if LLM omitted them.
        for trace_path in verified_trace_paths:
            if trace_path not in verified:
                verified.append(trace_path)
        return _ordered_unique(verified)


def _extract_search_symbols(*texts: str) -> list[str]:
    joined = "\n".join(texts)
    raw = (
        _BACKTICK_ID_RE.findall(joined)
        + _SNAKE_ID_RE.findall(joined)
        + _CAMEL_ID_RE.findall(joined)
    )
    filtered = [
        sym
        for sym in _ordered_unique(raw)
        if len(sym) >= 4 and sym not in _NOISE_IDENTIFIERS and not sym.startswith("__")
    ]
    return filtered[:_MAX_SEARCH_SYMBOLS]


def _is_test_path(path: str) -> bool:
    parts = [p.lower() for p in PurePosixPath(path).parts]
    if any(p in {"tests", "test", "testing", "regrtest_data"} for p in parts[:-1]):
        return True
    name = parts[-1] if parts else ""
    return name.startswith("test_") or name.endswith("_test.py") or name.endswith("Test.java")


def _format_repo_tree(repo_files: set[str], *, symbols: list[str] | None = None) -> str:
    if not repo_files:
        return ""
    prod: list[str] = []
    tests: list[str] = []
    for path in sorted(repo_files):
        parts = PurePosixPath(path).parts
        if any(part in _SKIP_DIRS for part in parts):
            continue
        if path.endswith((".py", ".java")):
            if _is_test_path(path):
                tests.append(path)
            else:
                prod.append(path)

    keywords = [s.lower() for s in (symbols or []) if len(s) >= 4]
    if keywords:
        matched = [p for p in prod if any(k in p.lower() for k in keywords)]
        matched_set = set(matched)
        rest = [p for p in prod if p not in matched_set]
        ordered = matched + rest + tests
    else:
        ordered = prod + tests

    out: list[str] = []
    total = 0
    for path in ordered:
        if total + len(path) + 1 > _MAX_TREE_CHARS:
            out.append("... [truncated]")
            break
        out.append(path)
        total += len(path) + 1
    return "\n".join(out)


def _verified_paths_from_text(text: str, repo_files: set[str]) -> list[str]:
    if not repo_files:
        return []
    found: list[str] = []
    for token in _ordered_unique(_PATH_RE.findall(text)):
        resolved = _resolve_repo_path(token, repo_files)
        if resolved is not None:
            found.append(resolved)
    return _ordered_unique(found)


def _resolve_repo_path(raw: str, repo_files: set[str]) -> str | None:
    if not repo_files:
        return None
    cleaned = raw.strip().strip("`\"'")
    for prefix in ("/workspace/", "/testbed/"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if cleaned in repo_files:
        return cleaned
    suffix = "/" + cleaned
    matches = sorted(f for f in repo_files if f.endswith(suffix))
    if len(matches) == 1:
        return matches[0]
    if matches:
        non_tests = [m for m in matches if "test" not in m.lower()]
        if len(non_tests) == 1:
            return non_tests[0]
    return None


def _parse_files(text: str) -> list[str]:
    """Parse a file list from LLM output; tolerate fenced JSON or regex fallback."""
    fence = re.search(r"```(?:json)?\n(.*?)```", text, re.DOTALL)
    candidate = fence.group(1).strip() if fence else text.strip()
    try:
        data = json.loads(candidate)
        if isinstance(data, dict) and isinstance(data.get("files"), list):
            return _ordered_unique([str(f) for f in data["files"]])
        if isinstance(data, list):
            return _ordered_unique([str(f) for f in data])
    except (json.JSONDecodeError, TypeError):
        pass
    return _ordered_unique(_PATH_RE.findall(text))
