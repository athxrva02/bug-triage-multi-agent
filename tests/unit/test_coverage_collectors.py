"""Unit tests for sandboxed Python & Java SBFL coverage collectors."""

from __future__ import annotations

import json

from app.agents.coverage import (
    JavaCoverageCollector,
    ProfileCoverageCollector,
    PythonCoverageCollector,
    build_java_spectrum,
    parse_jacoco_xml,
    parse_spectrum_json,
)
from app.agents.sbfl import rank_suspicious
from app.agents.types import Language
from app.sandbox.interface import RunResult


class ScriptedSandbox:
    """Fake sandbox answering scripted commands by prefix/substring match."""

    def __init__(self, responses: list[RunResult]) -> None:
        self._responses = list(responses)
        self.commands: list[list[str]] = []

    def prepare(self, repo: str, ref: str):  # type: ignore[no-untyped-def]
        return None

    def run(self, cmd: list[str], timeout: int, *, network: bool = False) -> RunResult:
        self.commands.append(list(cmd))
        if self._responses:
            return self._responses.pop(0)
        return RunResult(stdout="", stderr="", exit_code=0, duration=0.05, timed_out=False)

    def read_file(self, path: str) -> bytes:
        return b""

    def write_file(self, path: str, data: bytes) -> None:
        return None

    def destroy(self) -> None:
        return None


def test_parse_spectrum_json_valid_and_degenerate() -> None:
    payload = json.dumps(
        {
            "total_failed": 1,
            "total_passed": 2,
            "coverage": {"src/mod.py:10": [1, 0], "src/util.py:5": [1, 2]},
        }
    )
    spectrum = parse_spectrum_json(payload)
    assert spectrum is not None
    assert spectrum.total_failed == 1
    assert spectrum.total_passed == 2
    ranked = rank_suspicious(spectrum)
    assert ranked[0][0] == "src/mod.py:10"

    assert parse_spectrum_json("") is None
    assert parse_spectrum_json("not json") is None
    assert (
        parse_spectrum_json(json.dumps({"total_failed": 0, "total_passed": 2, "coverage": {}}))
        is None
    )


def test_python_coverage_collector_parses_sandbox_json_output() -> None:
    payload = json.dumps(
        {
            "total_failed": 1,
            "total_passed": 3,
            "coverage": {"pkg/core.py:22": [1, 0], "pkg/core.py:10": [1, 3]},
        }
    )
    sbx = ScriptedSandbox(
        [
            RunResult(
                stdout=f"noise\n__SBFL_JSON__:{payload}\n",
                stderr="",
                exit_code=0,
                duration=0.2,
                timed_out=False,
            )
        ]
    )
    collector = PythonCoverageCollector()
    spectrum = collector.collect(sbx)
    assert spectrum is not None
    assert spectrum.coverage["pkg/core.py:22"] == (1, 0)
    assert sbx.commands[0][:2] == ["python", "-c"]


def test_python_coverage_collector_falls_back_to_none_when_unavailable() -> None:
    sbx = ScriptedSandbox(
        [
            RunResult(
                stdout="",
                stderr="No module named coverage",
                exit_code=0,
                duration=0.05,
                timed_out=False,
            )
        ]
    )
    assert PythonCoverageCollector().collect(sbx) is None


JACOCO_FAIL_XML = """<?xml version="1.0" encoding="UTF-8"?>
<report name="demo">
  <package name="com/example/app">
    <sourcefile name="Parser.java">
      <line nr="10" mi="0" ci="3" mb="0" cb="0"/>
      <line nr="25" mi="0" ci="2" mb="0" cb="1"/>
      <line nr="30" mi="4" ci="0" mb="0" cb="0"/>
    </sourcefile>
  </package>
</report>
"""

JACOCO_PASS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<report name="demo">
  <package name="com/example/app">
    <sourcefile name="Parser.java">
      <line nr="10" mi="0" ci="3" mb="0" cb="0"/>
      <line nr="25" mi="2" ci="0" mb="0" cb="0"/>
    </sourcefile>
  </package>
</report>
"""


def test_parse_jacoco_xml_resolves_repo_paths_and_ranks_fault_line() -> None:
    repo_files = {"src/main/java/com/example/app/Parser.java", "pom.xml"}
    fail_lines = parse_jacoco_xml(JACOCO_FAIL_XML, repo_files=repo_files)
    assert "src/main/java/com/example/app/Parser.java:10" in fail_lines
    assert "src/main/java/com/example/app/Parser.java:25" in fail_lines
    assert "src/main/java/com/example/app/Parser.java:30" not in fail_lines

    spectrum = build_java_spectrum(
        fail_xmls=[JACOCO_FAIL_XML],
        pass_xmls=[JACOCO_PASS_XML],
        repo_files=repo_files,
        total_failed=1,
        total_passed=1,
    )
    assert spectrum is not None
    ranked = rank_suspicious(spectrum)
    # Line 25 was only hit by the failing test -> highest Ochiai suspiciousness.
    assert ranked[0][0] == "src/main/java/com/example/app/Parser.java:25"


def test_java_coverage_collector_returns_none_when_no_jacoco_report() -> None:
    sbx = ScriptedSandbox(
        [
            RunResult(
                stdout="pom.xml\nsrc/main/java/App.java\n",
                stderr="",
                exit_code=0,
                duration=0.01,
                timed_out=False,
            ),
            RunResult(stdout="", stderr="", exit_code=0, duration=0.2, timed_out=False),
            RunResult(stdout="", stderr="", exit_code=0, duration=0.01, timed_out=False),
        ]
    )
    assert JavaCoverageCollector().collect(sbx) is None


def test_profile_coverage_collector_dispatches_by_detected_language() -> None:
    class FixedDetector:
        def __init__(self, lang: Language | None) -> None:
            self._lang = lang

        def detect(self, sandbox: object) -> Language | None:
            return self._lang

    calls: list[str] = []

    class StubCollector:
        def __init__(self, tag: str) -> None:
            self._tag = tag

        def collect(self, sandbox: object) -> None:
            calls.append(self._tag)
            return None

    py = StubCollector("py")
    java = StubCollector("java")
    sbx = ScriptedSandbox([])

    ProfileCoverageCollector(
        detector=FixedDetector(Language.PYTHON),
        collectors={Language.PYTHON: py, Language.JAVA: java},
    ).collect(sbx)
    assert calls == ["py"]

    ProfileCoverageCollector(
        detector=FixedDetector(Language.JAVA),
        collectors={Language.PYTHON: py, Language.JAVA: java},
    ).collect(sbx)
    assert calls == ["py", "java"]

    assert ProfileCoverageCollector(detector=FixedDetector(None)).collect(sbx) is None
