"""Unit tests for the Phase 3 LLM + SBFL Localize agent.

Combines spectrum-based suspiciousness, LLM code-search over the repo, and — when
available — a conclusive bisection introducing diff folded in as a strong prior.
A fake LLM provider returns fixtures; the coverage collector is injected.
"""

from __future__ import annotations

from app.agents.localize import LLMLocalizeAgent
from app.agents.sbfl import Spectrum
from app.agents.types import BisectionOutcome, BugReport, Language, Repro
from app.config.settings import ModelConfig
from app.providers.base import Completion, Message
from app.providers.client import LLMClient

REPORT = BugReport(repo="octo/repo", base_ref="v1", source="manual", title="crash", body="boom")
REPRO = Repro(
    script="s",
    language=Language.PYTHON,
    reproduced=True,
    reproduce_rate=1.0,
    n_runs=5,
    stack_trace='File "src/handler.py", line 3',
)
NO_BISECTION = BisectionOutcome(conclusive=False)


class FakeProvider:
    def __init__(self, text: str) -> None:
        self._text = text

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        **kw: object,
    ) -> Completion:
        return Completion(text=self._text, model=model)


def _llm(text: str) -> LLMClient:
    return LLMClient(FakeProvider(text), ModelConfig(provider="ollama", model="m"))


class FakeCoverage:
    def __init__(self, spectrum: Spectrum | None) -> None:
        self._spectrum = spectrum

    def collect(self, sandbox: object) -> Spectrum | None:
        return self._spectrum


class _NoSandbox:
    def prepare(self, repo, ref):  # type: ignore[no-untyped-def]
        return None

    def run(self, cmd, timeout, *, network=False):  # type: ignore[no-untyped-def]
        from app.sandbox.interface import RunResult

        return RunResult(stdout="", stderr="", exit_code=0, duration=0.0, timed_out=False)

    def read_file(self, path):  # type: ignore[no-untyped-def]
        return b""

    def write_file(self, path, data):  # type: ignore[no-untyped-def]
        return None

    def destroy(self):  # type: ignore[no-untyped-def]
        return None


def test_sbfl_scores_drive_ranking_when_no_prior() -> None:
    spectrum = Spectrum(
        total_failed=2,
        total_passed=2,
        coverage={"src/a.py": (2, 0), "src/b.py": (0, 2)},
    )
    agent = LLMLocalizeAgent(_llm('{"files": []}'), FakeCoverage(spectrum))
    loc = agent.localize(REPORT, REPRO, NO_BISECTION, _NoSandbox())
    files = [location.file for location in loc.locations]
    assert files[0] == "src/a.py"  # most suspicious first


def test_llm_code_search_files_are_included() -> None:
    agent = LLMLocalizeAgent(
        _llm('{"files": ["src/handler.py", "src/util.py"]}'), FakeCoverage(None)
    )
    loc = agent.localize(REPORT, REPRO, NO_BISECTION, _NoSandbox())
    files = [location.file for location in loc.locations]
    assert "src/handler.py" in files
    assert "src/util.py" in files


def test_bisection_prior_floats_to_top() -> None:
    spectrum = Spectrum(total_failed=1, total_passed=1, coverage={"src/a.py": (1, 0)})
    agent = LLMLocalizeAgent(_llm('{"files": ["src/a.py"]}'), FakeCoverage(spectrum))
    bisection = BisectionOutcome(introducing_commit="abc", conclusive=True)
    loc = agent.localize(
        REPORT, REPRO, bisection, _NoSandbox(), introducing_files=["src/culprit.py"]
    )
    assert loc.locations[0].file == "src/culprit.py"


def test_prior_defaults_to_files_on_the_bisection_outcome() -> None:
    # No explicit introducing_files: the agent reads them from the outcome.
    agent = LLMLocalizeAgent(_llm('{"files": []}'), FakeCoverage(None))
    bisection = BisectionOutcome(
        introducing_commit="abc", conclusive=True, introducing_files=["src/culprit.py"]
    )
    loc = agent.localize(REPORT, REPRO, bisection, _NoSandbox())
    assert loc.locations[0].file == "src/culprit.py"


def test_malformed_llm_output_is_tolerated() -> None:
    # Not JSON: fall back to extracting path-like tokens from the text.
    agent = LLMLocalizeAgent(
        _llm("I think the bug is in src/handler.py near the top."), FakeCoverage(None)
    )
    loc = agent.localize(REPORT, REPRO, NO_BISECTION, _NoSandbox())
    assert any(location.file == "src/handler.py" for location in loc.locations)


class RecordingSearchProvider:
    def __init__(self, text: str) -> None:
        self._text = text
        self.messages: list[list[Message]] = []

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        **kw: object,
    ) -> Completion:
        self.messages.append(list(messages))
        return Completion(text=self._text, model=model)


class RepoSandbox:
    """Fake sandbox returning tracked files and git grep matches."""

    def __init__(self, tracked_files: list[str], grep_stdout: str = "") -> None:
        self._tracked = tracked_files
        self._grep = grep_stdout
        self.commands: list[list[str]] = []

    def prepare(self, repo: str, ref: str):  # type: ignore[no-untyped-def]
        return None

    def run(self, cmd: list[str], timeout: int, *, network: bool = False):  # type: ignore[no-untyped-def]
        from app.sandbox.interface import RunResult

        self.commands.append(list(cmd))
        if cmd[:2] == ["git", "ls-files"]:
            return RunResult(
                stdout="\n".join(self._tracked) + "\n",
                stderr="",
                exit_code=0,
                duration=0.01,
                timed_out=False,
            )
        if cmd[:2] == ["git", "grep"]:
            return RunResult(
                stdout=self._grep,
                stderr="",
                exit_code=0 if self._grep else 1,
                duration=0.01,
                timed_out=False,
            )
        return RunResult(stdout="", stderr="", exit_code=0, duration=0.01, timed_out=False)

    def read_file(self, path: str) -> bytes:
        return b""

    def write_file(self, path: str, data: bytes) -> None:
        return None

    def destroy(self) -> None:
        return None


def test_repo_aware_search_filters_hallucinated_paths_and_injects_grep() -> None:
    provider = RecordingSearchProvider(
        '{"files": ["src/hallucinated.py", "handler.py", "src/util.py"]}'
    )
    sbx = RepoSandbox(
        tracked_files=["src/pkg/handler.py", "src/util.py", "docs/guide.md"],
        grep_stdout="src/pkg/handler.py:12:def parse_widget(raw):\n",
    )
    report = BugReport(
        repo="octo/repo",
        base_ref="v1",
        source="manual",
        title="parse_widget fails on empty input",
        body="Calling `parse_widget` raises ValueError.",
    )
    agent = LLMLocalizeAgent(
        LLMClient(provider, ModelConfig(provider="ollama", model="m")),
        FakeCoverage(None),
    )
    loc = agent.localize(report, REPRO, NO_BISECTION, sbx)
    files = [location.file for location in loc.locations]

    assert "src/hallucinated.py" not in files
    assert "src/pkg/handler.py" in files
    assert "src/util.py" in files
    assert any(cmd[:2] == ["git", "ls-files"] for cmd in sbx.commands)
    assert any(cmd[:2] == ["git", "grep"] for cmd in sbx.commands)
    user_prompt = provider.messages[0][1].content
    assert "src/pkg/handler.py:12:def parse_widget(raw):" in user_prompt


def test_line_level_sbfl_uses_max_per_file_so_bisection_prior_still_dominates() -> None:
    # 50 covered lines in a noisy helper must NOT sum above the bisection prior (2.0).
    cov = {f"src/noisy.py:{line}": (1, 1) for line in range(1, 51)}
    cov["src/real.py:42"] = (1, 0)
    spectrum = Spectrum(total_failed=1, total_passed=1, coverage=cov)
    agent = LLMLocalizeAgent(_llm('{"files": ["src/noisy.py"]}'), FakeCoverage(spectrum))
    bisection = BisectionOutcome(
        introducing_commit="abc", conclusive=True, introducing_files=["src/culprit.py"]
    )
    loc = agent.localize(REPORT, REPRO, bisection, _NoSandbox())
    assert loc.locations[0].file == "src/culprit.py"
    # Between SBFL files, src/real.py (max ochiai 1.0) must beat src/noisy.py (max ~0.707)
    real_loc = next(x for x in loc.locations if x.file == "src/real.py")
    assert real_loc.symbol == "line 42"


def test_repo_tree_and_grep_prioritize_production_files_over_tests() -> None:
    # Even with hundreds of alphabetically-earlier files, a keyword-matching
    # production module (e.g. django/db/models/query.py) must survive tree truncation
    # and appear before test matches in grep output.
    filler = [f"pkg/aaa/mod_{i:03d}.py" for i in range(250)]
    tracked = [*filler, "tests/test_bulk_create.py", "pkg/zzz/bulk_create.py"]
    grep_out = (
        "tests/test_bulk_create.py:10:def test_bulk_create():\n"
        "pkg/zzz/bulk_create.py:42:def bulk_create(objs):\n"
    )
    provider = RecordingSearchProvider('{"files": ["pkg/zzz/bulk_create.py"]}')
    sbx = RepoSandbox(tracked_files=tracked, grep_stdout=grep_out)
    report = BugReport(
        repo="octo/repo",
        base_ref="v1",
        source="manual",
        title="bulk_create ignores batch_size",
        body="Calling `bulk_create` ignores max_batch_size.",
    )
    agent = LLMLocalizeAgent(
        LLMClient(provider, ModelConfig(provider="ollama", model="m")),
        FakeCoverage(None),
    )
    loc = agent.localize(report, REPRO, NO_BISECTION, sbx)
    assert loc.locations[0].file == "pkg/zzz/bulk_create.py"
    user_prompt = provider.messages[0][1].content
    assert "pkg/zzz/bulk_create.py" in user_prompt
    assert user_prompt.index("pkg/zzz/bulk_create.py:42:") < user_prompt.index(
        "tests/test_bulk_create.py:10:"
    )
