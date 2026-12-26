"""Reference Remote MicroVM / gVisor Sandbox Gateway (FastAPI).

Run this service on a Linux host with gVisor (``runsc``) registered::

    export SANDBOX_GATEWAY_TOKEN="change-me"
    uvicorn app.sandbox.gateway:app --host 0.0.0.0 --port 8090

Any orchestrator or eval runner on macOS, Windows, or cloud serverless can then
set ``sandbox.backend: remote_microvm`` and execute untrusted repo commands
remotely inside hardened gVisor containers with zero local Docker dependency.

Safety controls:
- Constant-time Bearer token auth (returns 503 if token unconfigured, 401 if invalid).
- Strict repo/ref validation and workspace path confinement.
- Bounded concurrent sandbox cap (429 when saturated) and file payload cap (10 MB).
- Enforces gVisor (``runsc``) backend by default via :func:`build_sandbox_factory`.
"""

from __future__ import annotations

import base64
import hmac
import os
import threading
import uuid
from collections.abc import Callable

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.config.settings import SandboxSettings
from app.sandbox.factory import build_sandbox_factory
from app.sandbox.interface import Sandbox
from app.sandbox.remote import _sanitize_sandbox_path, _validate_git_ref
from app.vcs.publisher import _validate_repo

_MAX_FILE_BYTES = 10 * 1024 * 1024


class CreateSandboxRequest(BaseModel):
    repo: str
    ref: str
    image: str = "python:3.12-slim"
    workspace_dir: str = "/workspace"


class ExecRequest(BaseModel):
    cmd: list[str] = Field(min_length=1)
    timeout: int = Field(default=300, ge=1, le=3600)
    network: bool = False


class WriteFileRequest(BaseModel):
    path: str
    content_base64: str


def _verify_bearer(expected_token: str | None, authorization: str | None) -> None:
    if not expected_token:
        raise HTTPException(status_code=503, detail="sandbox gateway token not configured")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    provided = authorization[len("Bearer ") :].encode("utf-8")
    if not hmac.compare_digest(expected_token.encode("utf-8"), provided):
        raise HTTPException(status_code=401, detail="invalid bearer token")


def create_gateway_app(
    sandbox_factory: Callable[[], Sandbox],
    *,
    api_token: str | None,
    max_sandboxes: int = 8,
    workspace_dir: str = "/workspace",
) -> FastAPI:
    app = FastAPI(title="Bug Triage Sandbox Gateway")
    lock = threading.Lock()
    active: dict[str, Sandbox] = {}

    def auth(authorization: str | None = Header(default=None)) -> None:
        _verify_bearer(api_token, authorization)

    def _get_sandbox(sandbox_id: str) -> Sandbox:
        with lock:
            sbx = active.get(sandbox_id)
        if sbx is None:
            raise HTTPException(status_code=404, detail="sandbox not found")
        return sbx

    @app.get("/healthz")
    def healthz() -> dict[str, object]:
        with lock:
            count = len(active)
        return {"status": "ok", "active_sandboxes": count}

    @app.post("/v1/sandboxes", status_code=201, dependencies=[Depends(auth)])
    def create_sandbox(req: CreateSandboxRequest) -> dict[str, str]:
        try:
            safe_repo = _validate_repo(req.repo)
            safe_ref = _validate_git_ref(req.ref)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        with lock:
            if len(active) >= max_sandboxes:
                raise HTTPException(status_code=429, detail="max concurrent sandboxes reached")
            sandbox_id = f"sbx-{uuid.uuid4().hex[:12]}"
            sbx = sandbox_factory()
            active[sandbox_id] = sbx

        try:
            sbx.prepare(safe_repo, safe_ref)
        except Exception as exc:
            with lock:
                active.pop(sandbox_id, None)
            sbx.destroy()
            raise HTTPException(status_code=500, detail=f"sandbox prepare failed: {exc}") from exc

        return {"sandbox_id": sandbox_id, "workspace_dir": workspace_dir}

    @app.post("/v1/sandboxes/{sandbox_id}/exec", dependencies=[Depends(auth)])
    def exec_cmd(sandbox_id: str, req: ExecRequest) -> dict[str, object]:
        sbx = _get_sandbox(sandbox_id)
        res = sbx.run(req.cmd, req.timeout, network=req.network)
        return {
            "stdout": res.stdout,
            "stderr": res.stderr,
            "exit_code": res.exit_code,
            "duration": res.duration,
            "timed_out": res.timed_out,
        }

    @app.get("/v1/sandboxes/{sandbox_id}/files", dependencies=[Depends(auth)])
    def read_file(sandbox_id: str, path: str) -> dict[str, str]:
        sbx = _get_sandbox(sandbox_id)
        try:
            safe_path = _sanitize_sandbox_path(path, workspace_dir=workspace_dir)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            raw = sbx.read_file(safe_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="file not found") from exc
        return {"content_base64": base64.b64encode(raw).decode("ascii")}

    @app.put("/v1/sandboxes/{sandbox_id}/files", status_code=204, dependencies=[Depends(auth)])
    def write_file(sandbox_id: str, req: WriteFileRequest) -> Response:
        sbx = _get_sandbox(sandbox_id)
        try:
            safe_path = _sanitize_sandbox_path(req.path, workspace_dir=workspace_dir)
            raw = base64.b64decode(req.content_base64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"invalid file request: {exc}") from exc
        if len(raw) > _MAX_FILE_BYTES:
            raise HTTPException(status_code=413, detail="file payload exceeds 10 MB limit")
        sbx.write_file(safe_path, raw)
        return Response(status_code=204)

    @app.delete("/v1/sandboxes/{sandbox_id}", status_code=204, dependencies=[Depends(auth)])
    def destroy_sandbox(sandbox_id: str) -> Response:
        with lock:
            sbx = active.pop(sandbox_id, None)
        if sbx is not None:
            sbx.destroy()
        return Response(status_code=204)

    return app


def _build_default_app() -> FastAPI:
    factory = build_sandbox_factory(SandboxSettings(backend="gvisor"))
    return create_gateway_app(
        factory,
        api_token=os.environ.get("SANDBOX_GATEWAY_TOKEN"),
    )


app = _build_default_app()
