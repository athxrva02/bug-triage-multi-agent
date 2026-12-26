"""Sandboxed per-test SBFL coverage collectors (Python ``coverage`` & Java JaCoCo).

Every coverage run executes untrusted repository code strictly inside the
injected ``Sandbox`` (gVisor container, network off). Parsing of untrusted
``.coverage`` SQLite databases happens inside the sandbox via ``coverage.CoverageData``
so host ``libsqlite3`` is never exposed and both ``line_bits`` and ``branch=true``
arc schemas work natively.
"""

from __future__ import annotations

import json
import shlex
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import PurePosixPath

from app.agents.localize import CoverageCollector
from app.agents.sbfl import Spectrum
from app.agents.types import Language
from app.sandbox.interface import Sandbox
from app.sandbox.profiles import LanguageDetector, SandboxLanguageDetector

_PY_COV_TIMEOUT = 240
_JAVA_COV_TIMEOUT = 360
_GIT_TIMEOUT = 60
_MARKER = "__SBFL_JSON__:"

# Self-contained in-sandbox Python script that runs the repro under coverage,
# selects a bounded set of passing test files for Ochiai contrast, and prints
# a single JSON line prefixed by ``__SBFL_JSON__:``.
_PYTHON_SBFL_SCRIPT = """
import json, os, pathlib, subprocess, sys
try:
    import coverage
except Exception:
    sys.exit(0)

root = pathlib.Path.cwd().resolve()
repro = sys.argv[1] if len(sys.argv) > 1 else "repro_test.py"
max_tests = int(sys.argv[2]) if len(sys.argv) > 2 else 10
if not (root / repro).exists():
    sys.exit(0)

def rel_repo_file(filename: str) -> str | None:
    try:
        p = pathlib.Path(filename).resolve().relative_to(root).as_posix()
    except Exception:
        return None
    if p == repro or not p.endswith(".py"):
        return None
    parts = pathlib.PurePosixPath(p).parts
    if any(part.startswith("test") or part == "tests" for part in parts):
        return None
    if any(part in ("site-packages", "dist-packages", ".venv", "venv") for part in parts):
        return None
    return p

def read_lines(data_file: str) -> set[str]:
    out: set[str] = set()
    if not os.path.exists(data_file):
        return out
    data = coverage.CoverageData(basename=data_file)
    try:
        data.read()
    except Exception:
        return out
    for fname in data.measured_files():
        rel = rel_repo_file(fname)
        if rel is None:
            continue
        lines = data.lines(fname) or []
        for ln in lines:
            out.add(f"{rel}:{ln}")
    return out

fail_cov = "/tmp/.cov_fail"
if os.path.exists(fail_cov):
    os.remove(fail_cov)
try:
    res = subprocess.run(
        [sys.executable, "-m", "coverage", "run", f"--data-file={fail_cov}", "--source=.", repro],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=60,
        check=False,
    )
except Exception:
    sys.exit(0)
fail_lines = read_lines(fail_cov)
if res.returncode == 0 or not fail_lines:
    sys.exit(0)

counts: dict[str, list[int]] = {el: [1, 0] for el in fail_lines}
total_failed = 1
total_passed = 0

hit_stems = {pathlib.PurePosixPath(el.split(":", 1)[0]).stem for el in fail_lines}
test_files: list[pathlib.Path] = []
for base in ("tests", "test"):
    d = root / base
    if d.is_dir():
        test_files.extend(sorted(d.rglob("test_*.py")))
        test_files.extend(sorted(d.rglob("*_test.py")))
seen_t: set[pathlib.Path] = set()
unique_tests: list[pathlib.Path] = []
for tf in test_files:
    if tf not in seen_t and tf.name != repro:
        seen_t.add(tf)
        unique_tests.append(tf)

unique_tests.sort(key=lambda p: (0 if any(s in p.stem for s in hit_stems) else 1, str(p)))

for idx, tf in enumerate(unique_tests[:max_tests]):
    cov_path = f"/tmp/.cov_pass_{idx}"
    if os.path.exists(cov_path):
        os.remove(cov_path)
    try:
        cov_cmd = [
            sys.executable, "-m", "coverage", "run",
            f"--data-file={cov_path}", "--source=.", "-m", "pytest", "-q", str(tf),
        ]
        tr = subprocess.run(
            cov_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30,
            check=False,
        )
    except Exception:
        continue
    covered = read_lines(cov_path)
    if not covered:
        continue
    if tr.returncode == 0:
        total_passed += 1
        for el in covered:
            if el in counts:
                counts[el][1] += 1
            else:
                counts[el] = [0, 1]
    else:
        total_failed += 1
        for el in covered:
            if el in counts:
                counts[el][0] += 1
            else:
                counts[el] = [1, 0]

payload = {
    "total_failed": total_failed,
    "total_passed": total_passed,
    "coverage": counts,
}
print("__SBFL_JSON__:" + json.dumps(payload))
"""


def parse_spectrum_json(text: str) -> Spectrum | None:
    """Parse a JSON spectrum emitted by the in-sandbox Python coverage script."""
    if not text.strip():
        return None
    candidate = text.strip()
    for line in reversed(text.splitlines()):
        if _MARKER in line:
            candidate = line.split(_MARKER, 1)[1].strip()
            break
    try:
        raw = json.loads(candidate)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(raw, dict):
        return None
    try:
        spectrum = Spectrum.model_validate(raw)
    except Exception:
        return None
    if spectrum.total_failed <= 0 or not spectrum.coverage:
        return None
    return spectrum


class PythonCoverageCollector:
    """Sandboxed per-test SBFL collector using Python ``coverage``."""

    def __init__(self, *, repro_filename: str = "repro_test.py", max_passing_tests: int = 10):
        self._repro_filename = repro_filename
        self._max_passing_tests = max_passing_tests

    def collect(self, sandbox: Sandbox) -> Spectrum | None:
        """Run repro + bounded passing tests under ``coverage`` inside the sandbox."""
        result = sandbox.run(
            [
                "python",
                "-c",
                _PYTHON_SBFL_SCRIPT,
                self._repro_filename,
                str(self._max_passing_tests),
            ],
            timeout=_PY_COV_TIMEOUT,
        )
        if result.timed_out:
            return None
        return parse_spectrum_json(result.stdout)


def parse_jacoco_xml(xml_text: str, *, repo_files: set[str] | None = None) -> set[str]:
    """Extract covered ``repo/path/File.java:line`` elements from a JaCoCo XML report."""
    if not xml_text.strip():
        return set()
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return set()

    covered: set[str] = set()
    for pkg in root.findall(".//package"):
        pkg_name = (pkg.get("name") or "").strip("/")
        for src in pkg.findall("sourcefile"):
            src_name = src.get("name") or ""
            if not src_name:
                continue
            rel_hint = f"{pkg_name}/{src_name}" if pkg_name else src_name
            resolved = _resolve_java_path(rel_hint, repo_files)
            for line_el in src.findall("line"):
                ci = int(line_el.get("ci", "0"))
                cb = int(line_el.get("cb", "0"))
                nr = line_el.get("nr")
                if nr and (ci > 0 or cb > 0):
                    covered.add(f"{resolved}:{nr}")
    return covered


def build_java_spectrum(
    *,
    fail_xmls: list[str],
    pass_xmls: list[str],
    repo_files: set[str] | None = None,
    total_failed: int = 1,
    total_passed: int = 0,
) -> Spectrum | None:
    """Build a :class:`Spectrum` from failing and passing JaCoCo XML reports."""
    if total_failed <= 0:
        return None
    fail_covered: set[str] = set()
    for xml in fail_xmls:
        fail_covered |= parse_jacoco_xml(xml, repo_files=repo_files)
    if not fail_covered:
        return None

    pass_covered: set[str] = set()
    for xml in pass_xmls:
        pass_covered |= parse_jacoco_xml(xml, repo_files=repo_files)

    all_elements = fail_covered | pass_covered
    coverage: dict[str, tuple[int, int]] = {}
    for el in all_elements:
        f_cov = total_failed if el in fail_covered else 0
        p_cov = max(1, total_passed) if (el in pass_covered and total_passed > 0) else 0
        coverage[el] = (f_cov, p_cov)

    return Spectrum(
        total_failed=total_failed,
        total_passed=total_passed,
        coverage=coverage,
    )


def _resolve_java_path(rel_hint: str, repo_files: set[str] | None) -> str:
    if not repo_files:
        return rel_hint
    if rel_hint in repo_files:
        return rel_hint
    suffix = "/" + rel_hint
    matches = sorted(f for f in repo_files if f.endswith(suffix))
    if len(matches) == 1:
        return matches[0]
    if matches:
        # Prefer production source under src/main/java over test sources.
        main = [m for m in matches if "src/main/" in m]
        return main[0] if main else matches[0]
    return rel_hint


class JavaCoverageCollector:
    """Sandboxed SBFL collector parsing JaCoCo XML under Maven or Gradle."""

    def __init__(self, *, repro_filename: str = "ReproTest.java") -> None:
        self._repro_name = PurePosixPath(repro_filename).stem

    def collect(self, sandbox: Sandbox) -> Spectrum | None:
        """Collect failing + passing JaCoCo XML reports in the sandbox; None if unavailable."""
        ls_res = sandbox.run(["git", "ls-files"], timeout=_GIT_TIMEOUT)
        repo_files = {line.strip() for line in ls_res.stdout.splitlines() if line.strip()}
        is_maven = "pom.xml" in repo_files

        q_name = shlex.quote(self._repro_name)
        q_not_name = shlex.quote(f"!{self._repro_name}")
        fail_cmd = (
            f"mvn -q -B -Dtest={q_name} -Dmaven.test.failure.ignore=true test jacoco:report"
            if is_maven
            else f"./gradlew test --tests {q_name} jacocoTestReport --continue"
        )
        sandbox.run(["sh", "-c", fail_cmd], timeout=_JAVA_COV_TIMEOUT)
        fail_xmls = self._read_jacoco_reports(sandbox)
        if not fail_xmls:
            return None

        # Clear prior JaCoCo XML reports before running the passing suite slice.
        sandbox.run(
            [
                "sh",
                "-c",
                "find . -path '*/site/jacoco/jacoco.xml' -delete "
                "-o -path '*/reports/jacoco/test/jacocoTestReport.xml' -delete",
            ],
            timeout=_GIT_TIMEOUT,
        )
        pass_cmd = (
            f"mvn -q -B -Dtest={q_not_name} -Dmaven.test.failure.ignore=true test jacoco:report"
            if is_maven
            else "./gradlew test jacocoTestReport --continue"
        )
        pass_res = sandbox.run(["sh", "-c", pass_cmd], timeout=_JAVA_COV_TIMEOUT)
        pass_xmls = self._read_jacoco_reports(sandbox) if not pass_res.timed_out else []

        return build_java_spectrum(
            fail_xmls=fail_xmls,
            pass_xmls=pass_xmls,
            repo_files=repo_files,
            total_failed=1,
            total_passed=1 if pass_xmls else 0,
        )

    def _read_jacoco_reports(self, sandbox: Sandbox) -> list[str]:
        found = sandbox.run(
            [
                "find",
                ".",
                "-path",
                "*/site/jacoco/jacoco.xml",
                "-o",
                "-path",
                "*/reports/jacoco/test/jacocoTestReport.xml",
            ],
            timeout=_GIT_TIMEOUT,
        )
        xmls: list[str] = []
        for raw_path in found.stdout.splitlines():
            path = raw_path.strip().removeprefix("./")
            if not path:
                continue
            try:
                xmls.append(sandbox.read_file(path).decode("utf-8", "replace"))
            except (FileNotFoundError, OSError):
                continue
        return xmls


class ProfileCoverageCollector:
    """Dispatches SBFL coverage collection by detected repository language."""

    def __init__(
        self,
        detector: LanguageDetector | None = None,
        collectors: Mapping[Language, CoverageCollector] | None = None,
    ) -> None:
        self._detector: LanguageDetector = detector or SandboxLanguageDetector()
        self._collectors: dict[Language, CoverageCollector] = (
            dict(collectors)
            if collectors is not None
            else {
                Language.PYTHON: PythonCoverageCollector(),
                Language.JAVA: JavaCoverageCollector(),
            }
        )

    def collect(self, sandbox: Sandbox) -> Spectrum | None:
        """Detect language in ``sandbox`` and delegate to its coverage collector."""
        language = self._detector.detect(sandbox)
        if language is None:
            return None
        collector = self._collectors.get(language)
        if collector is None:
            return None
        return collector.collect(sandbox)
