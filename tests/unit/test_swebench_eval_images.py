"""Unit tests for official SWE-bench Docker images, repro driver, and ground-truth scorer."""

from __future__ import annotations

from pathlib import Path

from app.config.settings import load_settings
from app.eval.swebench import (
    Instance,
    SwebenchReproSynthesizer,
    build_test_command,
    score_swebench_patch,
    swebench_docker_image,
)
from app.sandbox.config import SandboxConfig, build_run_kwargs
from app.sandbox.interface import RunResult, Workspace


def test_swebench_docker_image_uses_dockerhub_1776_encoding() -> None:
    assert (
        swebench_docker_image("astropy__astropy-8872", arch="x86_64")
        == "swebench/sweb.eval.x86_64.astropy_1776_astropy-8872:latest"
    )
    assert (
        swebench_docker_image("scikit-learn__scikit-learn-14053", arch="arm64")
        == "swebench/sweb.eval.arm64.scikit-learn_1776_scikit-learn-14053:latest"
    )


def test_build_test_command_handles_pytest_django_and_sympy() -> None:
    pytest_inst = Instance(
        instance_id="astropy__astropy-12907",
        repo="astropy/astropy",
        base_commit="abc",
        problem_statement="bug",
        fail_to_pass=["astropy/modeling/tests/test_separable.py::test_separable"],
    )
    cmd = build_test_command(pytest_inst, pytest_inst.fail_to_pass)
    assert cmd[:4] == ["python", "-m", "pytest", "-q"]
    assert "astropy/modeling/tests/test_separable.py::test_separable" in cmd

    django_inst = Instance(
        instance_id="django__django-11490",
        repo="django/django",
        base_commit="abc",
        problem_statement="bug",
        fail_to_pass=[
            "test_union_with_values (queries.test_qs_combinators.QuerySetSetOperationTests)"
        ],
    )
    dj_cmd = build_test_command(django_inst, django_inst.fail_to_pass)
    assert dj_cmd[:3] == ["python", "tests/runtests.py", "--parallel=1"]
    assert "queries.test_qs_combinators.QuerySetSetOperationTests.test_union_with_values" in dj_cmd

    sympy_inst = Instance(
        instance_id="sympy__sympy-15599",
        repo="sympy/sympy",
        base_commit="abc",
        problem_statement="bug",
        fail_to_pass=["test_Mod"],
        test_patch="diff --git a/sympy/core/tests/test_arit.py b/sympy/core/tests/test_arit.py\n"
        "--- a/sympy/core/tests/test_arit.py\n+++ b/sympy/core/tests/test_arit.py\n",
    )
    sy_cmd = build_test_command(sympy_inst, sympy_inst.fail_to_pass)
    assert sy_cmd[:3] == ["python", "-m", "pytest"]
    assert "sympy/core/tests/test_arit.py" in sy_cmd
    assert "-k" in sy_cmd and "test_Mod" in sy_cmd


def test_swebench_repro_synthesizer_emits_valid_python_script() -> None:
    inst = Instance(
        instance_id="astropy__astropy-12907",
        repo="astropy/astropy",
        base_commit="abc",
        problem_statement="bug",
        fail_to_pass=["astropy/modeling/tests/test_separable.py::test_separable"],
        test_patch="diff --git a/tests/t.py b/tests/t.py\n--- a/tests/t.py\n+++ b/tests/t.py\n",
    )
    from app.eval.swebench import to_bug_report

    script = SwebenchReproSynthesizer(inst).synthesize(to_bug_report(inst), attempt=0)
    assert script is not None
    # Must be valid Python syntax (never raw unified diff!).
    compile(script, "repro_test.py", "exec")
    assert "git" in script and "pytest" in script


def test_score_swebench_patch_applies_fix_and_test_patch_and_runs_f2p() -> None:
    class ScorerSandbox:
        def __init__(self, *, test_exit: int = 0) -> None:
            self._test_exit = test_exit
            self.commands: list[list[str]] = []
            self.destroyed = False

        def prepare(self, repo: str, ref: str) -> Workspace:
            return Workspace(repo=repo, ref=ref, volume="v")

        def run(self, cmd: list[str], timeout: int, *, network: bool = False) -> RunResult:
            self.commands.append(list(cmd))
            code = self._test_exit if "pytest" in cmd else 0
            return RunResult(stdout="", stderr="", exit_code=code, duration=0.1, timed_out=False)

        def read_file(self, path: str) -> bytes:
            return b""

        def write_file(self, path: str, data: bytes) -> None:
            return None

        def destroy(self) -> None:
            self.destroyed = True

    inst = Instance(
        instance_id="astropy__astropy-12907",
        repo="astropy/astropy",
        base_commit="abc",
        problem_statement="bug",
        fail_to_pass=["tests/test_x.py::test_bug"],
        test_patch=(
            "diff --git a/tests/test_x.py b/tests/test_x.py\n"
            "--- a/tests/test_x.py\n+++ b/tests/test_x.py\n"
        ),
    )
    sbx_ok = ScorerSandbox(test_exit=0)
    assert score_swebench_patch(inst, "diff --git a/a.py b/a.py\n", lambda: sbx_ok) is True
    assert sbx_ok.destroyed is True
    assert any(cmd[:2] == ["git", "apply"] for cmd in sbx_ok.commands)
    assert any("pytest" in cmd for cmd in sbx_ok.commands)

    sbx_fail = ScorerSandbox(test_exit=1)
    assert score_swebench_patch(inst, "diff --git a/a.py b/a.py\n", lambda: sbx_fail) is False
    assert sbx_fail.destroyed is True


def test_sandbox_config_passes_environment_and_eval_gemini_yaml_loads() -> None:
    cfg = SandboxConfig(
        workspace_dir="/testbed", env={"HOME": "/tmp", "CONDA_DEFAULT_ENV": "testbed"}
    )
    kwargs = build_run_kwargs(cfg, ["python"], workspace_volume="vol")
    assert kwargs["environment"] == {"HOME": "/tmp", "CONDA_DEFAULT_ENV": "testbed"}
    assert kwargs["working_dir"] == "/testbed"

    yaml_path = Path("app/config/eval_gemini.yaml")
    settings = load_settings(yaml_path)
    assert settings.agents.fix.provider == "gemini"
    assert settings.agents.fix.api_key_env == "GEMINI_API_KEY"
    assert settings.sandbox.backend == "gvisor"

    groq_settings = load_settings(Path("app/config/eval_groq.yaml"))
    assert groq_settings.agents.fix.provider == "openai_compatible"
    assert groq_settings.agents.fix.endpoint == "https://api.groq.com/openai/v1"
    assert groq_settings.agents.fix.api_key_env == "GROQ_API_KEY"
    assert groq_settings.fix.max_context_chars <= 16_000


def test_groq_duration_rate_limit_header_parsing() -> None:
    import httpx
    from app.providers.hosted import _parse_duration_seconds, _retry_delay

    assert _parse_duration_seconds("4.2s") == 4.2
    assert _parse_duration_seconds("1m5s") == 65.0
    assert _parse_duration_seconds("500ms") == 0.5
    resp = httpx.Response(429, headers={"x-ratelimit-reset-tokens": "3.5s"})
    assert _retry_delay(resp, default=1.0) == 3.5


def test_repro_synthesizer_is_python36_compatible() -> None:
    from app.eval.swebench import to_bug_report

    inst = Instance(
        instance_id="django__django-11951",
        repo="django/django",
        base_commit="abc",
        problem_statement="bulk_create",
        fail_to_pass=["test_x (bulk_create.tests.BulkCreateTests)"],
        test_patch="diff --git a/tests/a.py b/tests/a.py\n--- a/tests/a.py\n+++ b/tests/a.py\n",
    )
    script = SwebenchReproSynthesizer(inst).synthesize(to_bug_report(inst), 0)
    assert script is not None
    assert "capture_output=" not in script
    assert "stdout=subprocess.PIPE" in script
