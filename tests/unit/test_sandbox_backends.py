"""Unit tests for pluggable sandbox backends and the remote microVM adapter."""

from __future__ import annotations

import base64
import json
import textwrap
from pathlib import Path

import httpx
import pytest
from app.config.settings import SandboxSettings, load_settings
from app.sandbox.config import SandboxConfig, build_run_kwargs
from app.sandbox.factory import build_sandbox_factory
from app.sandbox.gvisor import GvisorSandbox
from app.sandbox.interface import Sandbox
from app.sandbox.remote import RemoteMicroVMSandbox


def test_remote_microvm_sandbox_full_lifecycle() -> None:
    seen: list[tuple[str, str, dict[str, object] | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        seen.append((request.method, request.url.path, body))
        path = request.url.path
        if request.method == "POST" and path == "/v1/sandboxes":
            assert request.headers["authorization"] == "Bearer sbx-secret"
            return httpx.Response(201, json={"sandbox_id": "vm-123", "workspace_dir": "/workspace"})
        if request.method == "POST" and path == "/v1/sandboxes/vm-123/exec":
            return httpx.Response(
                200,
                json={
                    "stdout": "hello\n",
                    "stderr": "",
                    "exit_code": 0,
                    "duration": 0.12,
                    "timed_out": False,
                },
            )
        if request.method == "PUT" and path == "/v1/sandboxes/vm-123/files":
            return httpx.Response(204)
        if request.method == "GET" and path == "/v1/sandboxes/vm-123/files":
            if request.url.params.get("path") == "missing.py":
                return httpx.Response(404, json={"error": "not found"})
            encoded = base64.b64encode(b"print('ok')\n").decode("ascii")
            return httpx.Response(200, json={"content_base64": encoded})
        if request.method == "DELETE" and path == "/v1/sandboxes/vm-123":
            return httpx.Response(204)
        return httpx.Response(404)

    sbx = RemoteMicroVMSandbox(
        endpoint="https://microvm.test/v1",
        api_key="sbx-secret",
        config=SandboxConfig(image="python:3.12-slim", cpu_limit=2.0, mem_limit="2g"),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert isinstance(sbx, Sandbox)

    ws = sbx.prepare("octo/repo", "main")
    assert ws.repo == "octo/repo"
    assert ws.volume == "vm-123"

    res = sbx.run(["pytest", "-q"], timeout=60)
    assert res.exit_code == 0
    assert res.stdout == "hello\n"
    exec_body = seen[1][2]
    assert isinstance(exec_body, dict)
    assert exec_body["network"] is False
    assert exec_body["cmd"] == ["pytest", "-q"]

    sbx.write_file("src/mod.py", b"print('ok')\n")
    assert sbx.read_file("src/mod.py") == b"print('ok')\n"

    with pytest.raises(FileNotFoundError):
        sbx.read_file("missing.py")

    sbx.destroy()
    assert seen[-1][:2] == ("DELETE", "/v1/sandboxes/vm-123")


def test_remote_microvm_guards_security_and_timeouts() -> None:
    # Plain HTTP to non-localhost remote host must be rejected.
    with pytest.raises(ValueError, match="https://"):
        RemoteMicroVMSandbox(endpoint="http://remote.example.com/v1", api_key="k")

    # Localhost HTTP is permitted for local microVM daemons.
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/sandboxes"):
            return httpx.Response(201, json={"sandbox_id": "vm-t"})
        if request.url.path.endswith("/exec"):
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(204)

    sbx = RemoteMicroVMSandbox(
        endpoint="http://127.0.0.1:8080/v1",
        api_key="k",
        client=httpx.Client(transport=httpx.MockTransport(timeout_handler)),
    )
    with pytest.raises(RuntimeError, match="prepare"):
        sbx.run(["echo", "hi"], timeout=5)

    sbx.prepare("octo/repo", "HEAD")
    res = sbx.run(["sleep", "99"], timeout=1)
    assert res.timed_out is True
    assert res.exit_code == -1

    with pytest.raises(ValueError, match="Unsafe"):
        sbx.read_file("../etc/passwd")
    with pytest.raises(ValueError, match="Unsafe"):
        sbx.write_file("../../pwn", b"x")


def test_docker_vm_preserves_all_hardening_except_runsc_runtime() -> None:
    cfg = SandboxConfig(runtime=None, image="python:3.12-slim")
    kwargs = build_run_kwargs(cfg, ["pytest"], workspace_volume="vol-1", network=False)
    assert "runtime" not in kwargs
    assert kwargs["network_mode"] == "none"
    assert kwargs["cap_drop"] == ["ALL"]
    assert kwargs["security_opt"] == ["no-new-privileges"]
    assert kwargs["read_only"] is True
    assert kwargs["user"] == "10001:10001"
    assert kwargs["pids_limit"] == 512


def test_sandbox_factory_dispatches_all_three_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    class DummyDocker:
        pass

    # 1. gVisor (default)
    gvisor_factory = build_sandbox_factory(
        SandboxSettings(backend="gvisor"), docker_client=DummyDocker()
    )
    sbx_g = gvisor_factory()
    assert isinstance(sbx_g, GvisorSandbox)

    # 2. docker_vm (explicit opt-in on macOS/Windows desktop VM hosts)
    import sys

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    vm_factory = build_sandbox_factory(
        SandboxSettings(backend="docker_vm"), docker_client=DummyDocker()
    )
    sbx_v = vm_factory()
    assert isinstance(sbx_v, GvisorSandbox)

    # 3. remote_microvm (no Docker client needed!)
    monkeypatch.setenv("TEST_SBX_KEY", "remote-token")
    remote_factory = build_sandbox_factory(
        SandboxSettings(
            backend="remote_microvm",
            remote_endpoint="https://microvm.example.com/v1",
            remote_api_key_env="TEST_SBX_KEY",
        )
    )
    sbx_r = remote_factory()
    assert isinstance(sbx_r, RemoteMicroVMSandbox)

    # Missing remote_endpoint or missing env var raises cleanly.
    with pytest.raises(ValueError, match="remote_endpoint"):
        build_sandbox_factory(SandboxSettings(backend="remote_microvm"))

    monkeypatch.delenv("MISSING_SBX_KEY", raising=False)
    with pytest.raises(ValueError, match="MISSING_SBX_KEY"):
        build_sandbox_factory(
            SandboxSettings(
                backend="remote_microvm",
                remote_endpoint="https://microvm.example.com/v1",
                remote_api_key_env="MISSING_SBX_KEY",
            )
        )


def test_sandbox_settings_loads_from_yaml_without_leaking_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MY_SBX_SECRET", "super-secret-value")
    cfg_path = tmp_path / "settings.yaml"
    cfg_path.write_text(
        textwrap.dedent(
            """
            database_url: postgresql+psycopg://localhost/triage
            agents:
              triage:       {provider: ollama, model: "llama3.1:8b"}
              reproduction: {provider: ollama, model: "qwen2.5-coder:14b"}
              fix:          {provider: ollama, model: "qwen2.5-coder:32b"}
              selection:    {provider: ollama, model: "qwen2.5-coder:32b"}
              reviewer:     {provider: ollama, model: "llama3.1:8b"}
              embedding:    {provider: ollama, model: "nomic-embed-text"}
            sandbox:
              backend: remote_microvm
              remote_endpoint: "https://microvm.example.com/v1"
              remote_api_key_env: MY_SBX_SECRET
              cpu_limit: 4.0
              mem_limit: "4g"
            """
        )
    )
    settings = load_settings(cfg_path)
    assert settings.sandbox.backend == "remote_microvm"
    assert settings.sandbox.cpu_limit == 4.0
    assert settings.sandbox.resolve_remote_api_key() == "super-secret-value"
    assert "super-secret-value" not in settings.model_dump_json()


def test_sandbox_security_regression_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    # 1. runtime='runc' is forbidden by SandboxConfig validator.
    with pytest.raises(ValueError, match="runc"):
        SandboxConfig(runtime="runc")

    # 2. docker_vm is blocked on Linux and with remote DOCKER_HOST.
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(RuntimeError, match="macOS/Windows"):
        build_sandbox_factory(SandboxSettings(backend="docker_vm"))

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("DOCKER_HOST", "ssh://user@linux-box")
    with pytest.raises(RuntimeError, match="DOCKER_HOST"):
        build_sandbox_factory(SandboxSettings(backend="docker_vm"))
    monkeypatch.delenv("DOCKER_HOST", raising=False)

    # 3. remote_api_key_env rejects raw secrets / lowercase strings.
    with pytest.raises(ValueError, match="environment variable name"):
        SandboxSettings(backend="remote_microvm", remote_api_key_env="sk-raw-secret-123")

    # 4. RemoteMicroVMSandbox rejects absolute paths outside workspace, allows /workspace/*,
    #    rejects embedded URL creds, rejects invalid sandbox_id "..", and handles null exit_code.
    with pytest.raises(ValueError, match="credentials"):
        RemoteMicroVMSandbox(endpoint="https://user:pass@microvm.test/v1")

    def bad_id_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(201, json={"sandbox_id": ".."})

    bad_sbx = RemoteMicroVMSandbox(
        endpoint="https://microvm.test/v1",
        client=httpx.Client(transport=httpx.MockTransport(bad_id_handler)),
    )
    with pytest.raises(ValueError, match="sandbox_id"):
        bad_sbx.prepare("octo/repo", "main")

    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/sandboxes"):
            return httpx.Response(201, json={"sandbox_id": "vm-ok", "workspace_dir": "/workspace"})
        if request.url.path.endswith("/exec"):
            return httpx.Response(
                200,
                json={
                    "stdout": "",
                    "stderr": "",
                    "exit_code": None,
                    "duration": None,
                    "timed_out": True,
                },
            )
        if request.method == "PUT":
            return httpx.Response(204)
        return httpx.Response(500)  # DELETE error must not raise out of finally

    sbx = RemoteMicroVMSandbox(
        endpoint="https://microvm.test/v1",
        client=httpx.Client(transport=httpx.MockTransport(ok_handler)),
    )
    sbx.prepare("octo/repo", "main")
    # /workspace/bisect.sh is normalized inside workspace_dir
    sbx.write_file("/workspace/bisect.sh", b"#!/bin/sh\n")
    # /etc/passwd outside workspace_dir is rejected
    with pytest.raises(ValueError, match="outside workspace"):
        sbx.read_file("/etc/passwd")
    # JSON null exit_code/duration handled cleanly
    res = sbx.run(["sleep", "5"], timeout=1)
    assert res.exit_code == -1 and res.timed_out is True
    # destroy() logs and does not raise on HTTP 500
    sbx.destroy()
