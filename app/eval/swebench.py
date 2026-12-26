"""SWE-bench Verified adapter, official Docker image sandbox, and ground-truth scorer.

Supports both offline JSONL fixtures and live evaluation against official
SWE-bench Verified Docker images (``swebench/sweb.eval.<arch>.<id>:latest``)
running under hardened gVisor (``runsc``) containers.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from app.agents.fix import modified_files_from_diff
from app.agents.types import BugReport
from app.sandbox.config import SandboxConfig, build_run_kwargs
from app.sandbox.gvisor import GvisorSandbox
from app.sandbox.interface import RunResult, Sandbox, Workspace

_HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
_DJANGO_TEST_RE = re.compile(r"^(\S+)\s+\(([^)]+)\)$")
_SWEBENCH_WORKSPACE = "/testbed"
_SWEBENCH_PATH = (
    "/opt/miniconda3/envs/testbed/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
)
_SWEBENCH_ENV: dict[str, str] = {
    "PATH": _SWEBENCH_PATH,
    "CONDA_DEFAULT_ENV": "testbed",
    "HOME": "/tmp",
    "PYTHONDONTWRITEBYTECODE": "1",
}


class Instance(BaseModel):
    """A single SWE-bench Verified instance."""

    instance_id: str
    repo: str  # owner/name
    base_commit: str
    problem_statement: str
    fail_to_pass: list[str] = Field(default_factory=list)
    pass_to_pass: list[str] = Field(default_factory=list)
    test_patch: str = ""
    reference_patch: str = ""


def swebench_docker_image(instance_id: str, *, arch: str = "x86_64") -> str:
    """Return the official Docker Hub image name for a SWE-bench Verified instance."""
    encoded = instance_id.lower().replace("__", "_1776_")
    return f"swebench/sweb.eval.{arch}.{encoded}:latest"


def load_instances(path: str | Path) -> list[Instance]:
    """Load instances from a JSONL file (one instance per line)."""
    lines = Path(path).read_text().splitlines()
    return [Instance.model_validate(json.loads(line)) for line in lines if line.strip()]


def _parse_test_list(raw: object) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            return [raw]
    return []


def fetch_hf_swebench_instances(
    *,
    dataset: str = "princeton-nlp/SWE-bench_Verified",
    config: str = "default",
    split: str = "test",
    page_size: int = 100,
    client: httpx.Client | None = None,
) -> list[Instance]:
    """Fetch SWE-bench Verified rows via the public HuggingFace Datasets Server API."""
    owns_client = client is None
    http = client or httpx.Client(timeout=60.0)
    instances: list[Instance] = []
    offset = 0
    try:
        while True:
            resp = http.get(
                _HF_ROWS_URL,
                params={
                    "dataset": dataset,
                    "config": config,
                    "split": split,
                    "offset": offset,
                    "length": page_size,
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            rows = payload.get("rows") or []
            if not rows:
                break
            for item in rows:
                row = item.get("row") or {}
                instances.append(
                    Instance(
                        instance_id=str(row["instance_id"]),
                        repo=str(row["repo"]),
                        base_commit=str(row["base_commit"]),
                        problem_statement=str(row.get("problem_statement") or ""),
                        fail_to_pass=_parse_test_list(
                            row.get("FAIL_TO_PASS") or row.get("fail_to_pass")
                        ),
                        pass_to_pass=_parse_test_list(
                            row.get("PASS_TO_PASS") or row.get("pass_to_pass")
                        ),
                        test_patch=str(row.get("test_patch") or ""),
                        reference_patch=str(row.get("patch") or row.get("reference_patch") or ""),
                    )
                )
            offset += len(rows)
            total = int(payload.get("num_rows_total") or 0)
            if total and offset >= total:
                break
    finally:
        if owns_client:
            http.close()
    return instances


def to_bug_report(instance: Instance) -> BugReport:
    """Map an instance onto the pipeline input."""
    title = (
        instance.problem_statement.strip().splitlines()[0]
        if instance.problem_statement
        else (instance.instance_id)
    )
    return BugReport(
        repo=instance.repo,
        base_ref=instance.base_commit,
        source="swebench",
        source_ref=instance.instance_id,
        title=title[:200],
        body=instance.problem_statement,
    )


def _django_label(test_spec: str) -> str:
    match = _DJANGO_TEST_RE.match(test_spec.strip())
    if match:
        method, cls_path = match.group(1), match.group(2)
        return f"{cls_path}.{method}"
    return test_spec.strip()


def build_test_command(instance: Instance, tests: list[str]) -> list[str]:
    """Build the sandbox command to execute ``tests`` for ``instance.repo``."""
    if not tests:
        return ["python", "-m", "pytest", "-q", "--tb=short"]

    repo = instance.repo.lower()
    if repo == "django/django":
        labels = [_django_label(t) for t in tests]
        return ["python", "tests/runtests.py", "--parallel=1", *labels]

    if repo == "sympy/sympy":
        test_files = [p for p in modified_files_from_diff(instance.test_patch) if p.endswith(".py")]
        expr = " or ".join(tests)
        return ["python", "-m", "pytest", "-q", "--tb=short", "-k", expr, *test_files]

    return ["python", "-m", "pytest", "-q", "--tb=short", *tests]


def build_regression_command(instance: Instance, *, max_tests: int = 15) -> list[str]:
    """Build a fast, targeted regression test command from ``pass_to_pass``."""
    if instance.pass_to_pass:
        return build_test_command(instance, instance.pass_to_pass[:max_tests])
    test_files = [p for p in modified_files_from_diff(instance.test_patch) if p.endswith(".py")]
    if test_files and instance.repo.lower() != "django/django":
        return ["python", "-m", "pytest", "-q", "--tb=short", *test_files]
    return ["python", "-m", "pytest", "-q", "--ignore=repro_test.py"]


class InstanceReproSynthesizer:
    """Phase 2 synthesizer: the repro is the instance's fail-to-pass test."""

    def __init__(self, instance: Instance) -> None:
        self._instance = instance

    def synthesize(self, report: BugReport, attempt: int) -> str | None:
        if self._instance.test_patch:
            return self._instance.test_patch
        if self._instance.fail_to_pass:
            return "# fail-to-pass\n" + "\n".join(self._instance.fail_to_pass)
        return None


class SwebenchReproSynthesizer:
    """Generates a self-contained Python repro driver for official SWE-bench images.

    The script applies ``instance.test_patch``, runs the repo-appropriate test
    runner on ``instance.fail_to_pass``, restores ONLY the files touched by
    ``test_patch`` in ``finally:``, and exits with the test runner's status code.
    """

    def __init__(self, instance: Instance) -> None:
        self._instance = instance

    def synthesize(self, report: BugReport, attempt: int) -> str | None:
        if not self._instance.fail_to_pass and not self._instance.test_patch:
            return None
        cmd = build_test_command(self._instance, self._instance.fail_to_pass)
        touched = modified_files_from_diff(self._instance.test_patch, include_deleted=True)
        patch_lit = json.dumps(self._instance.test_patch)
        cmd_lit = json.dumps(cmd)
        touched_lit = json.dumps(touched)
        return (
            "import subprocess, sys, tempfile\n"
            f"TEST_PATCH = {patch_lit}\n"
            f"CMD = {cmd_lit}\n"
            f"TOUCHED = {touched_lit}\n"
            "applied = False\n"
            "try:\n"
            "    if TEST_PATCH.strip():\n"
            "        with tempfile.NamedTemporaryFile('w', suffix='.patch', dir='/tmp', "
            "delete=False) as f:\n"
            "            f.write(TEST_PATCH + ('\\n' if not TEST_PATCH.endswith('\\n') else ''))\n"
            "            patch_file = f.name\n"
            "        chk = subprocess.run(['git', 'apply', '--check', patch_file], "
            "stdout=subprocess.PIPE, stderr=subprocess.PIPE)\n"
            "        if chk.returncode == 0:\n"
            "            res = subprocess.run(['git', 'apply', patch_file], "
            "stdout=subprocess.PIPE, stderr=subprocess.PIPE)\n"
            "            applied = res.returncode == 0\n"
            "    proc = subprocess.run(CMD)\n"
            "    sys.exit(proc.returncode)\n"
            "finally:\n"
            "    if applied and TOUCHED:\n"
            "        subprocess.run(['git', 'checkout', '--', *TOUCHED], "
            "stdout=subprocess.PIPE, stderr=subprocess.PIPE)\n"
        )


class SwebenchImageSandbox:
    """Hardened gVisor sandbox backed by an official SWE-bench Verified image.

    Populates a size-capped ``10001:10001``-owned tmpfs volume from ``/testbed``
    inside a single hardened ``runsc`` copy container, then mounts that volume
    directly at ``/testbed`` so conda editable installs and compiled C/Cython
    extensions work out of the box with ``read_only=True`` and ``network=none``.
    """

    def __init__(
        self,
        *,
        image: str,
        docker_client: Any,
        runtime: str | None = "runsc",
        cpu_limit: float = 2.0,
        mem_limit: str = "4g",
        timeout_seconds: int = 300,
        prune_image_on_destroy: bool = False,
    ) -> None:
        self._image = image
        self._client = docker_client
        self._prune_image = prune_image_on_destroy
        self._config = SandboxConfig(
            runtime=runtime,
            image=image,
            workspace_dir=_SWEBENCH_WORKSPACE,
            cpu_limit=cpu_limit,
            mem_limit=mem_limit,
            timeout_seconds=timeout_seconds,
            env=_SWEBENCH_ENV,
        )
        self._inner = GvisorSandbox(self._config, docker_client)

    def prepare(self, repo: str, ref: str) -> Workspace:
        self._ensure_image()
        ws = self._inner.prepare(repo, ref)
        # Copy /testbed from the image into the private 10001:10001 tmpfs volume
        # by mounting the volume at /mnt/ws inside one hardened container.
        copy_cfg = self._config.model_copy(update={"workspace_dir": "/mnt/ws"})
        kwargs = build_run_kwargs(
            copy_cfg,
            [
                "sh",
                "-c",
                "cp -RP /testbed/. /mnt/ws/ && "
                "find /mnt/ws -mindepth 1 ! -type l -exec chmod u+w {} +",
            ],
            workspace_volume=ws.volume,
            network=False,
        )
        kwargs["working_dir"] = "/"
        container = self._client.containers.run(self._image, **kwargs)
        try:
            res = container.wait(timeout=120)
            if int(res["StatusCode"]) != 0:
                err = container.logs(stdout=True, stderr=True).decode("utf-8", "replace")
                raise RuntimeError(f"Failed to seed /testbed volume from {self._image}: {err}")
        finally:
            container.remove(force=True)
        return ws

    def _ensure_image(self) -> None:
        if not hasattr(self._client, "images"):
            return
        try:
            self._client.images.get(self._image)
        except Exception:
            self._client.images.pull(self._image)

    def run(self, cmd: list[str], timeout: int, *, network: bool = False) -> RunResult:
        return self._inner.run(cmd, timeout, network=network)

    def read_file(self, path: str) -> bytes:
        return self._inner.read_file(path)

    def write_file(self, path: str, data: bytes) -> None:
        self._inner.write_file(path, data)

    def destroy(self) -> None:
        try:
            self._inner.destroy()
        finally:
            if self._prune_image and hasattr(self._client, "images"):
                with contextlib.suppress(Exception):
                    self._client.images.remove(self._image, force=True)


def score_swebench_patch(
    instance: Instance,
    diff: str,
    sandbox_factory: Callable[[], Sandbox],
    *,
    timeout: int = 300,
) -> bool:
    """Ground-truth SWE-bench scorer: apply fix + test_patch in a clean sandbox and verify F2P."""
    if not diff.strip():
        return False
    sbx = sandbox_factory()
    try:
        sbx.prepare(instance.repo, instance.base_commit)
        fix_payload = diff if diff.endswith("\n") else diff + "\n"
        sbx.write_file("eval_fix.patch", fix_payload.encode("utf-8"))
        applied_fix = sbx.run(["git", "apply", "eval_fix.patch"], timeout=60)
        sbx.run(["rm", "-f", "eval_fix.patch"], timeout=30)
        if applied_fix.exit_code != 0:
            return False

        if instance.test_patch.strip():
            tp = (
                instance.test_patch
                if instance.test_patch.endswith("\n")
                else instance.test_patch + "\n"
            )
            sbx.write_file("eval_test.patch", tp.encode("utf-8"))
            applied_test = sbx.run(["git", "apply", "eval_test.patch"], timeout=60)
            sbx.run(["rm", "-f", "eval_test.patch"], timeout=30)
            if applied_test.exit_code != 0:
                return False

        f2p_cmd = build_test_command(instance, instance.fail_to_pass)
        f2p = sbx.run(f2p_cmd, timeout=timeout)
        if f2p.exit_code != 0:
            return False

        if instance.pass_to_pass:
            p2p_cmd = build_test_command(instance, instance.pass_to_pass[:10])
            p2p = sbx.run(p2p_cmd, timeout=timeout)
            if p2p.exit_code != 0:
                return False
        return True
    finally:
        sbx.destroy()
