"""Unit tests for the Phase 3 LLM Fix agent.

Generates k candidate patches conditioned on the failure context, runs the suite
on each in the sandbox, then a Selection step ranks survivors against the issue
description (not only test pass/fail). Fake LLM providers return fixtures; a fake
sandbox answers git-apply / suite / reset commands.
"""

from __future__ import annotations

from app.agents.fix import LLMFixAgent
from app.agents.types import (
    BisectionOutcome,
    BugReport,
    Candidate,
    FaultLocation,
    Language,
    Localization,
    Repro,
)
from app.config.settings import ModelConfig
from app.providers.base import Completion, Message
from app.providers.client import LLMClient

REPORT = BugReport(
    repo="octo/repo", base_ref="v1", source="manual", title="IndexError", body="boom"
)
REPRO = Repro(script="s", language=Language.PYTHON, reproduced=True, reproduce_rate=1.0, n_runs=5)
LOCALIZATION = Localization(locations=[FaultLocation(file="src/mod.py", score=1.0)])
NO_BISECTION = BisectionOutcome(conclusive=False)

DIFF = (
    "```diff\n"
    "diff --git a/src/mod.py b/src/mod.py\n"
    "--- a/src/mod.py\n"
    "+++ b/src/mod.py\n"
    "@@ -1,2 +1,2 @@\n"
    "-    return items[0]\n"
    "+    return items[0] if items else None\n"
    "```\n"
)


class QueueProvider:
    """Returns queued texts in order (one per complete call)."""

    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        **kw: object,
    ) -> Completion:
        text = self._texts.pop(0) if self._texts else ""
        return Completion(text=text, model=model)


def _client(texts: list[str]) -> LLMClient:
    return LLMClient(QueueProvider(texts), ModelConfig(provider="ollama", model="m"))


class KeyedSandbox:
    def __init__(self, *, apply_code: int = 0, suite_code: int = 0) -> None:
        self._apply_code = apply_code
        self._suite_code = suite_code
        self.commands: list[list[str]] = []

    def prepare(self, repo, ref):  # type: ignore[no-untyped-def]
        return None

    def run(self, cmd, timeout, *, network=False):  # type: ignore[no-untyped-def]
        from app.sandbox.interface import RunResult

        self.commands.append(cmd)
        if "apply" in cmd:
            code = self._apply_code
        elif "checkout" in cmd:
            code = 0
        else:
            code = self._suite_code
        return RunResult(stdout="", stderr="", exit_code=code, duration=0.1, timed_out=False)

    def read_file(self, path):  # type: ignore[no-untyped-def]
        return b""

    def write_file(self, path, data):  # type: ignore[no-untyped-def]
        return None

    def destroy(self):  # type: ignore[no-untyped-def]
        return None


def _agent(gen_texts: list[str], *, selection_text: str = "0", k: int = 3) -> LLMFixAgent:
    return LLMFixAgent(_client(gen_texts), _client([selection_text]), k=k)


def test_generates_k_candidates_and_runs_suite_each() -> None:
    agent = _agent([DIFF, DIFF, DIFF], k=3)
    sbx = KeyedSandbox(apply_code=0, suite_code=0)
    candidates = agent.generate_candidates(REPORT, REPRO, LOCALIZATION, NO_BISECTION, sbx)
    assert len(candidates) == 3
    assert all(c.kind == "llm_candidate" for c in candidates)
    assert all(c.suite_passed is True for c in candidates)
    # the diff fence is stripped
    assert "```" not in candidates[0].diff
    assert candidates[0].files_touched == 1
    # suite was actually run in the sandbox
    assert any("pytest" in c or "apply" in c for c in sbx.commands)


def test_candidate_that_fails_to_apply_is_marked_not_passing() -> None:
    agent = _agent([DIFF], k=1)
    sbx = KeyedSandbox(apply_code=1)  # git apply fails
    candidates = agent.generate_candidates(REPORT, REPRO, LOCALIZATION, NO_BISECTION, sbx)
    assert len(candidates) == 1
    assert candidates[0].suite_passed is False


def test_empty_llm_output_yields_no_candidate() -> None:
    agent = _agent(["not a diff at all"], k=1)
    sbx = KeyedSandbox()
    candidates = agent.generate_candidates(REPORT, REPRO, LOCALIZATION, NO_BISECTION, sbx)
    assert candidates == []


def test_selection_prefers_suite_passing_and_uses_llm_choice() -> None:
    passing_a = Candidate(
        kind="llm_candidate", diff="A", files_touched=1, lines_touched=2, suite_passed=True
    )
    passing_b = Candidate(
        kind="llm_candidate", diff="B", files_touched=1, lines_touched=2, suite_passed=True
    )
    failing = Candidate(
        kind="llm_candidate", diff="C", files_touched=1, lines_touched=2, suite_passed=False
    )
    # selection LLM picks index 1 among the survivors [passing_a, passing_b]
    agent = _agent([], selection_text="1")
    chosen = agent.select([passing_a, failing, passing_b], REPORT)
    assert chosen is passing_b
    assert chosen.selected is True
    assert chosen.kind == "selected"


def test_select_returns_none_when_empty() -> None:
    agent = _agent([], selection_text="0")
    assert agent.select([], REPORT) is None


class RecordingProvider:
    """Returns queued texts and records every messages list sent to the LLM."""

    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)
        self.calls: list[list[Message]] = []

    def complete(
        self,
        messages: list[Message],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        **kw: object,
    ) -> Completion:
        self.calls.append(list(messages))
        text = self._texts.pop(0) if self._texts else ""
        return Completion(text=text, model=model)


class StatefulSandbox:
    """In-memory workspace sandbox simulating read/write/git/repro/suite."""

    def __init__(
        self,
        files: dict[str, bytes],
        *,
        repro_codes: list[int] | None = None,
        repro_stderr: str = "AssertionError: empty list crashed",
        suite_code: int = 0,
        git_show_output: str = "",
        git_diff_output: str | None = None,
    ) -> None:
        self._initial = dict(files)
        self.files = dict(files)
        self._repro_codes = list(repro_codes if repro_codes is not None else [0])
        self._repro_stderr = repro_stderr
        self._suite_code = suite_code
        self._git_show_output = git_show_output
        self._git_diff_output = git_diff_output
        self.commands: list[list[str]] = []
        self.writes: list[tuple[str, bytes]] = []

    def prepare(self, repo: str, ref: str):  # type: ignore[no-untyped-def]
        return None

    def run(self, cmd: list[str], timeout: int, *, network: bool = False):  # type: ignore[no-untyped-def]
        from app.sandbox.interface import RunResult

        self.commands.append(list(cmd))
        if cmd[:2] == ["git", "show"]:
            return RunResult(
                stdout=self._git_show_output,
                stderr="",
                exit_code=0,
                duration=0.05,
                timed_out=False,
            )
        if cmd[:2] == ["git", "diff"]:
            out = self._git_diff_output if self._git_diff_output is not None else self._build_diff()
            return RunResult(stdout=out, stderr="", exit_code=0, duration=0.05, timed_out=False)
        if cmd[:2] == ["git", "checkout"]:
            for k, v in self._initial.items():
                self.files[k] = v
            return RunResult(stdout="", stderr="", exit_code=0, duration=0.05, timed_out=False)
        if cmd[:2] == ["git", "clean"]:
            keep = set(self._initial)
            for i, arg in enumerate(cmd):
                if arg == "-e" and i + 1 < len(cmd):
                    keep.add(cmd[i + 1])
            for k in list(self.files):
                if k not in keep:
                    del self.files[k]
            return RunResult(stdout="", stderr="", exit_code=0, duration=0.05, timed_out=False)
        if cmd[:2] in (["git", "reset"], ["git", "add"], ["mkdir", "-p"]):
            return RunResult(stdout="", stderr="", exit_code=0, duration=0.05, timed_out=False)
        if "repro_test.py" in cmd:
            code = self._repro_codes.pop(0) if self._repro_codes else 0
            stderr = self._repro_stderr if code != 0 else ""
            return RunResult(
                stdout="", stderr=stderr, exit_code=code, duration=0.05, timed_out=False
            )
        if cmd and cmd[0] == "pytest":
            return RunResult(
                stdout="",
                stderr="" if self._suite_code == 0 else "FAILED tests/test_mod.py",
                exit_code=self._suite_code,
                duration=0.1,
                timed_out=False,
            )
        return RunResult(stdout="", stderr="", exit_code=0, duration=0.05, timed_out=False)

    def read_file(self, path: str) -> bytes:
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]

    def write_file(self, path: str, data: bytes) -> None:
        self.writes.append((path, data))
        self.files[path] = data

    def destroy(self) -> None:
        return None

    def _build_diff(self) -> str:
        chunks: list[str] = []
        for path, new_bytes in sorted(self.files.items()):
            old_bytes = self._initial.get(path)
            if old_bytes == new_bytes or path == "repro_test.py":
                continue
            old_lines = (old_bytes or b"").decode().splitlines()
            new_lines = new_bytes.decode().splitlines()
            chunks.append(f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@")
            for line in old_lines:
                if line not in new_lines:
                    chunks.append(f"-{line}")
            for line in new_lines:
                if line not in old_lines:
                    chunks.append(f"+{line}")
        return "\n".join(chunks) + ("\n" if chunks else "")


SEARCH_REPLACE_FIX = (
    "FILE: src/mod.py\n"
    "<<<<<<< SEARCH\n"
    "def first(items):\n"
    "    return items[0]\n"
    "=======\n"
    "def first(items):\n"
    "    return items[0] if items else None\n"
    ">>>>>>> REPLACE\n"
)


def test_prompt_injects_real_file_contents_and_bisection_diff() -> None:
    src = b"import os\n\ndef first(items):\n    return items[0]\n"
    sbx = StatefulSandbox({"src/mod.py": src})
    rec = RecordingProvider([SEARCH_REPLACE_FIX])
    agent = LLMFixAgent(
        LLMClient(rec, ModelConfig(provider="ollama", model="m")),
        _client(["0"]),
        k=1,
    )
    repro = Repro(
        script="assert first([]) is None",
        language=Language.PYTHON,
        reproduced=True,
        reproduce_rate=1.0,
        n_runs=5,
        stack_trace='File "/workspace/src/mod.py", line 4, in first\nIndexError',
    )
    bisection = BisectionOutcome(
        introducing_commit="deadbeef",
        introducing_files=["src/mod.py"],
        introducing_diff=(
            "commit deadbeef\n-    return items[0] if items else None\n+    return items[0]\n"
        ),
        skip_ratio=0.0,
        conclusive=True,
    )

    candidates = agent.generate_candidates(REPORT, repro, LOCALIZATION, bisection, sbx)
    assert len(candidates) == 1
    assert candidates[0].repro_passed is True
    assert candidates[0].suite_passed is True
    assert candidates[0].regression_free is True

    user_prompt = rec.calls[0][1].content
    assert "return items[0]" in user_prompt
    assert "commit deadbeef" in user_prompt
    # Never prefix code lines with "4 | " inside code blocks (breaks SEARCH matching).
    assert "4 | " not in user_prompt


def test_search_replace_applies_via_sandbox_and_extracts_git_diff() -> None:
    src = b"def first(items):\n    return items[0]\n"
    sbx = StatefulSandbox({"src/mod.py": src}, repro_codes=[0], suite_code=0)
    agent = _agent([SEARCH_REPLACE_FIX], k=1)

    candidates = agent.generate_candidates(REPORT, REPRO, LOCALIZATION, NO_BISECTION, sbx)
    assert len(candidates) == 1
    assert "diff --git a/src/mod.py b/src/mod.py" in candidates[0].diff
    assert "+    return items[0] if items else None" in candidates[0].diff
    assert any(path == "src/mod.py" for path, _ in sbx.writes)
    # Clean workspace reset includes git clean -fd preserving repro_test.py
    assert any(
        cmd[:2] == ["git", "clean"] and "-fd" in cmd and "repro_test.py" in cmd
        for cmd in sbx.commands
    )


def test_fail_fast_repro_skips_full_suite_when_repro_fails() -> None:
    src = b"def first(items):\n    return items[0]\n"
    sbx = StatefulSandbox({"src/mod.py": src}, repro_codes=[1], suite_code=0)
    agent = LLMFixAgent(
        _client([SEARCH_REPLACE_FIX]),
        _client(["0"]),
        k=1,
        max_repair_turns=0,
    )

    candidates = agent.generate_candidates(REPORT, REPRO, LOCALIZATION, NO_BISECTION, sbx)
    assert len(candidates) == 1
    assert candidates[0].repro_passed is False
    assert candidates[0].suite_passed is False
    assert candidates[0].regression_free is None
    # Full pytest suite must NOT run when the fast repro still fails.
    assert not any(cmd and cmd[0] == "pytest" for cmd in sbx.commands)


def test_iterative_repair_loop_recovers_from_search_mismatch_and_repro_failure() -> None:
    src = b"def first(items):\n    return items[0]\n"
    # Turn 0: bad SEARCH block -> feedback
    # Turn 1: applies, but repro fails -> stderr feedback
    # Turn 2: applies, repro passes, suite passes!
    bad_search = (
        "FILE: src/mod.py\n<<<<<<< SEARCH\nnonexistent line\n=======\nfoo\n>>>>>>> REPLACE\n"
    )
    wrong_fix = (
        "FILE: src/mod.py\n"
        "<<<<<<< SEARCH\n"
        "    return items[0]\n"
        "=======\n"
        "    return items[1]\n"
        ">>>>>>> REPLACE\n"
    )
    sbx = StatefulSandbox(
        {"src/mod.py": src},
        repro_codes=[1, 0],
        repro_stderr="IndexError: list index out of range in items[1]",
        suite_code=0,
    )
    rec = RecordingProvider([bad_search, wrong_fix, SEARCH_REPLACE_FIX])
    agent = LLMFixAgent(
        LLMClient(rec, ModelConfig(provider="ollama", model="m")),
        _client(["0"]),
        k=1,
        max_repair_turns=2,
    )

    candidates = agent.generate_candidates(REPORT, REPRO, LOCALIZATION, NO_BISECTION, sbx)
    assert len(candidates) == 1
    assert candidates[0].repro_passed is True
    assert candidates[0].suite_passed is True
    assert len(rec.calls) == 3
    # Turn 1 prompt got the SEARCH mismatch feedback
    assert "SEARCH" in rec.calls[1][-1].content
    # Turn 2 prompt got the failing repro stderr feedback
    assert "items[1]" in rec.calls[2][-1].content


def test_search_replace_rejects_repro_file_and_ambiguous_match() -> None:
    src = b"def a():\n    return None\n\ndef b():\n    return None\n"
    hack_repro = (
        "FILE: repro_test.py\n<<<<<<< SEARCH\nassert False\n=======\npass\n>>>>>>> REPLACE\n"
    )
    ambiguous = (
        "FILE: src/mod.py\n"
        "<<<<<<< SEARCH\n    return None\n=======\n    return 1\n>>>>>>> REPLACE\n"
    )
    sbx = StatefulSandbox({"src/mod.py": src, "repro_test.py": b"assert False\n"})
    agent = LLMFixAgent(_client([hack_repro, ambiguous]), _client(["0"]), k=2, max_repair_turns=0)

    candidates = agent.generate_candidates(REPORT, REPRO, LOCALIZATION, NO_BISECTION, sbx)
    assert candidates == []
    # Original repro_test.py must not be overwritten by LLM edits
    assert sbx.files["repro_test.py"] == b"assert False\n"


def test_search_replace_handles_uniform_indent_shift_and_new_file() -> None:
    src = b"class Box:\n    def first(self, items):\n        return items[0]\n"
    # LLM forgot 4 spaces of class indent
    shifted = (
        "FILE: src/mod.py\n"
        "<<<<<<< SEARCH\n"
        "def first(self, items):\n"
        "    return items[0]\n"
        "=======\n"
        "def first(self, items):\n"
        "    return items[0] if items else None\n"
        ">>>>>>> REPLACE\n"
        "FILE: src/helpers/safe.py\n"
        "<<<<<<< SEARCH\n"
        "=======\n"
        "def safe() -> bool:\n"
        "    return True\n"
        ">>>>>>> REPLACE\n"
    )
    sbx = StatefulSandbox({"src/mod.py": src}, repro_codes=[0], suite_code=0)
    agent = LLMFixAgent(_client([shifted]), _client(["0"]), k=1, max_repair_turns=0)

    candidates = agent.generate_candidates(REPORT, REPRO, LOCALIZATION, NO_BISECTION, sbx)
    assert len(candidates) == 1
    assert candidates[0].suite_passed is True
    assert any(cmd == ["mkdir", "-p", "src/helpers"] for cmd in sbx.commands)
    assert any(cmd[:3] == ["git", "add", "-N"] for cmd in sbx.commands)


def test_symbol_and_pytest_tb_windowing_surfaces_deep_function_in_large_file() -> None:
    # Build a 400-line Python module where the target function sits past line 320.
    filler = "\n".join(f"def helper_{i}():\n    return {i}\n" for i in range(160))
    target_fn = "\ndef compute_batch_limit(max_batch):\n    return max_batch + 1\n"
    large_src = (filler + target_fn).encode("utf-8")
    fix_reply = (
        "FILE: src/big.py\n"
        "<<<<<<< SEARCH\n"
        "def compute_batch_limit(max_batch):\n"
        "    return max_batch + 1\n"
        "=======\n"
        "def compute_batch_limit(max_batch):\n"
        "    return max_batch\n"
        ">>>>>>> REPLACE\n"
    )
    sbx = StatefulSandbox({"src/big.py": large_src}, repro_codes=[0], suite_code=0)
    rec = RecordingProvider([fix_reply])
    agent = LLMFixAgent(
        LLMClient(rec, ModelConfig(provider="ollama", model="m")),
        _client(["0"]),
        k=1,
        max_repair_turns=0,
        max_context_chars=6_000,
    )
    report = BugReport(
        repo="octo/repo",
        base_ref="v1",
        source="manual",
        title="compute_batch_limit off by one",
        body="`compute_batch_limit` returns max_batch + 1 instead of max_batch.",
    )
    # Pytest --tb=short format (no `File "...", line N`)
    repro = Repro(
        script="assert False",
        language=Language.PYTHON,
        reproduced=True,
        reproduce_rate=1.0,
        n_runs=1,
        stack_trace="tests/test_big.py:12: in test_limit\nAssertionError: 11 != 10",
    )
    loc = Localization(locations=[FaultLocation(file="src/big.py", symbol=None, score=1.0)])
    candidates = agent.generate_candidates(report, repro, loc, NO_BISECTION, sbx)
    assert len(candidates) == 1
    assert candidates[0].suite_passed is True
    prompt = rec.calls[0][1].content
    assert "def compute_batch_limit(max_batch):" in prompt


def test_parse_search_replace_strips_line_annotations_and_accepts_bare_path() -> None:
    from app.agents.fix import parse_search_replace_blocks

    reply = (
        "### File: src/flask/blueprints.py (lines 1-120 of 500)\n"
        "<<<<<<< SEARCH\nold()\n=======\nnew()\n>>>>>>> REPLACE\n\n"
        "src/flask/app.py\n"
        "```python\n"
        "<<<<<<< SEARCH\nx = 1\n=======\nx = 2\n>>>>>>> REPLACE\n"
        "```\n"
    )
    blocks = parse_search_replace_blocks(reply)
    assert [b.file for b in blocks] == ["src/flask/blueprints.py", "src/flask/app.py"]


def test_find_symbol_lines_ranks_exact_deep_definition_above_early_mentions() -> None:
    from app.agents.fix import _find_symbol_lines

    # 10 early helper mentions of 'batch_size' must not crowd out an exact deep 'def bulk_create'.
    early = "\n\n".join(
        f"def early_{i}(batch_size=None):\n    x = batch_size\n" + "    pass\n" * 28
        for i in range(6)
    )
    deep = "\ndef bulk_create(self, objs, batch_size=None):\n    return batch_size\n"
    src = early + deep
    deep_line = src.splitlines().index("def bulk_create(self, objs, batch_size=None):") + 1
    found = _find_symbol_lines("django/db/models/query.py", src, ["bulk_create", "batch_size"])
    assert deep_line in found


def test_unified_diff_tampering_with_repro_file_is_rejected() -> None:
    tamper = (
        "```diff\n"
        "diff --git a/b/./repro_test.py b/./repro_test.py\n"
        "--- a/./repro_test.py\n"
        "+++ b/./repro_test.py\n"
        "@@ -1 +1 @@\n"
        "-assert False\n"
        "+pass\n"
        "```\n"
    )
    sbx = StatefulSandbox({"src/mod.py": b"x = 1\n", "repro_test.py": b"assert False\n"})
    agent = LLMFixAgent(_client([tamper]), _client(["0"]), k=1, max_repair_turns=0)
    assert agent.generate_candidates(REPORT, REPRO, LOCALIZATION, NO_BISECTION, sbx) == []


def test_rst_docstring_underline_does_not_corrupt_search_replace() -> None:
    src = b'def f(x):\n    """Doc.\n\nNotes\n=====\nUses x.\n    """\n    return x\n'
    edit = (
        "### File: src/mod.py\n"
        "<<<<<<< SEARCH\n"
        "Notes\n"
        "=====\n"
        "Uses x.\n"
        '    """\n'
        "    return x\n"
        "=======\n"
        "Notes\n"
        "=====\n"
        "Uses x safely.\n"
        '    """\n'
        "    return x or 0\n"
        ">>>>>>> REPLACE\n"
    )
    sbx = StatefulSandbox({"src/mod.py": src}, repro_codes=[0], suite_code=0)
    agent = LLMFixAgent(_client([edit]), _client(["0"]), k=1, max_repair_turns=0)
    candidates = agent.generate_candidates(REPORT, REPRO, LOCALIZATION, NO_BISECTION, sbx)
    assert len(candidates) == 1
    assert "+    return x or 0" in candidates[0].diff
