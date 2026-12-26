"""Unit tests for the RemoteMicroVM Sandbox Gateway + end-to-end client round-trip."""

from __future__ import annotations

import httpx
import pytest
from app.sandbox.gateway import create_gateway_app
from app.sandbox.interface import RunResult, Workspace
from app.sandbox.remote import RemoteMicroVMSandbox
from fastapi.testclient import TestClient


class InMemorySandbox:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.destroyed = False
        self.commands: list[tuple[list[str], bool]] = []

    def prepare(self, repo: str, ref: str) -> Workspace:
        return Workspace(repo=repo, ref=ref, volume="mem-vol")

    def run(self, cmd: list[str], timeout: int, *, network: bool = False) -> RunResult:
        self.commands.append((list(cmd), network))
        return RunResult(
            stdout=" ".join(cmd), stderr="", exit_code=0, duration=0.01, timed_out=False
        )

    def read_file(self, path: str) -> bytes:
        if path not in self.files:
            raise FileNotFoundError(path)
        return self.files[path]

    def write_file(self, path: str, data: bytes) -> None:
        self.files[path] = data

    def destroy(self) -> None:
        self.destroyed = True


def test_remote_microvm_client_roundtrips_through_gateway() -> None:
    created: list[InMemorySandbox] = []

    def factory() -> InMemorySandbox:
        s = InMemorySandbox()
        created.append(s)
        return s

    gw_app = create_gateway_app(factory, api_token="gw-secret", max_sandboxes=2)
    test_client = TestClient(gw_app)

    sbx = RemoteMicroVMSandbox(
        endpoint="http://localhost/v1",
        api_key="gw-secret",
        client=test_client,
    )
    ws = sbx.prepare("octo/repo", "main")
    assert ws.repo == "octo/repo"

    res = sbx.run(["pytest", "-q"], timeout=30)
    assert res.exit_code == 0
    assert res.stdout == "pytest -q"
    assert created[0].commands == [(["pytest", "-q"], False)]

    sbx.write_file("src/mod.py", b"x = 1\n")
    assert sbx.read_file("src/mod.py") == b"x = 1\n"
    with pytest.raises(FileNotFoundError):
        sbx.read_file("missing.py")

    sbx.destroy()
    assert created[0].destroyed is True
    assert test_client.get("/healthz").json() == {"status": "ok", "active_sandboxes": 0}


def test_gateway_enforces_auth_and_capacity_limit() -> None:
    unconfigured = TestClient(create_gateway_app(InMemorySandbox, api_token=None))
    assert (
        unconfigured.post("/v1/sandboxes", json={"repo": "octo/repo", "ref": "main"}).status_code
        == 503
    )

    client = TestClient(create_gateway_app(InMemorySandbox, api_token="tok", max_sandboxes=1))
    assert (
        client.post(
            "/v1/sandboxes",
            headers={"Authorization": "Bearer wrong"},
            json={"repo": "octo/repo", "ref": "main"},
        ).status_code
        == 401
    )

    headers = {"Authorization": "Bearer tok"}
    r1 = client.post("/v1/sandboxes", headers=headers, json={"repo": "octo/repo", "ref": "main"})
    assert r1.status_code == 201
    r2 = client.post("/v1/sandboxes", headers=headers, json={"repo": "octo/repo", "ref": "main"})
    assert r2.status_code == 429

    # Rejects path traversal via query param
    sid = r1.json()["sandbox_id"]
    bad_file = client.get(
        f"/v1/sandboxes/{sid}/files", headers=headers, params={"path": "/etc/passwd"}
    )
    assert bad_file.status_code == 400

    # Clean destroy frees capacity
    assert client.delete(f"/v1/sandboxes/{sid}", headers=headers).status_code == 204
    r3 = client.post("/v1/sandboxes", headers=headers, json={"repo": "octo/repo", "ref": "main"})
    assert r3.status_code == 201
    assert isinstance(httpx.Client(), httpx.Client)
