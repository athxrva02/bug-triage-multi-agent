"""Platform-agnostic remote microVM implementation of :class:`Sandbox`.

Executes untrusted repo builds, reproductions, bisections, and tests inside an
ephemeral remote microVM (Firecracker / gVisor gateway, Modal/E2B/Fly bridge,
or self-hosted Linux microVM service) over HTTPS. Requires zero local Docker or
Linux kernel support, so the orchestrator and eval CLI run identically on macOS,
Windows, and Linux.

HTTP contract (relative to ``endpoint``):
- ``POST   /sandboxes``               -> ``201 {"sandbox_id", "workspace_dir"}``
- ``POST   /sandboxes/{id}/exec``     -> ``200 {"stdout", "stderr", "exit_code", ...}``
- ``GET    /sandboxes/{id}/files?path=...`` -> ``200 {"content_base64": str}`` (or ``404``)
- ``PUT    /sandboxes/{id}/files``    -> ``204`` (JSON ``{"path", "content_base64"}``)
- ``DELETE /sandboxes/{id}``          -> ``204`` (idempotent on ``404``)
"""

from __future__ import annotations

import base64
import logging
import re
import time
from pathlib import PurePosixPath
from urllib.parse import quote, urlparse

import httpx

from app.sandbox.config import SandboxConfig
from app.sandbox.interface import RunResult, Workspace
from app.vcs.publisher import _validate_ref, _validate_repo

logger = logging.getLogger(__name__)

_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_SANDBOX_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_DESTROY_TIMEOUT = 15.0


def _validate_endpoint(endpoint: str) -> str:
    cleaned = endpoint.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.username or parsed.password:
        raise ValueError("RemoteMicroVMSandbox endpoint must not embed credentials in URL")
    if parsed.query or parsed.fragment:
        raise ValueError("RemoteMicroVMSandbox endpoint must not include query or fragment")
    if not parsed.hostname:
        raise ValueError(f"RemoteMicroVMSandbox endpoint is missing a hostname: {endpoint!r}")
    if parsed.scheme == "https":
        return cleaned
    if parsed.scheme == "http" and (parsed.hostname in _LOCAL_HOSTS):
        return cleaned
    raise ValueError(
        f"RemoteMicroVMSandbox endpoint must use https:// (or http://localhost): {endpoint!r}"
    )


def _validate_sandbox_id(raw: object) -> str:
    if not isinstance(raw, str) or not _SANDBOX_ID_RE.match(raw) or raw in (".", ".."):
        raise ValueError(f"Remote microVM service returned invalid sandbox_id: {raw!r}")
    return raw


def _sanitize_sandbox_path(path: str, *, workspace_dir: str = "/workspace") -> str:
    """Confine ``path`` strictly inside ``workspace_dir`` and return a workspace-relative path."""
    cleaned = path.strip()
    if not cleaned or "\x00" in cleaned or "\\" in cleaned:
        raise ValueError(f"Unsafe sandbox path rejected: {path!r}")
    p = PurePosixPath(cleaned)
    if any(part == ".." for part in p.parts):
        raise ValueError(f"Unsafe sandbox path traversal rejected: {path!r}")

    ws = PurePosixPath(workspace_dir)
    if p.is_absolute():
        try:
            rel = p.relative_to(ws)
        except ValueError as exc:
            raise ValueError(
                f"Unsafe absolute path outside workspace ({workspace_dir!r}): {path!r}"
            ) from exc
    else:
        rel = p

    normalized = rel.as_posix()
    if normalized in ("", ".", "/"):
        raise ValueError(f"Unsafe sandbox path rejected: {path!r}")
    return normalized


def _validate_git_ref(ref: str) -> str:
    safe = _validate_ref(ref)
    if safe.startswith("-"):
        raise ValueError(f"Invalid git ref (leading dash rejected): {ref!r}")
    return safe


class RemoteMicroVMSandbox:
    """Ephemeral, hardened remote microVM sandbox communicating over HTTPS."""

    def __init__(
        self,
        *,
        endpoint: str,
        api_key: str | None = None,
        config: SandboxConfig | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._endpoint = _validate_endpoint(endpoint)
        self._api_key = api_key
        self._config = config or SandboxConfig()
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=float(self._config.timeout_seconds + 30))
        self._sandbox_id: str | None = None
        self._workspace_dir: str = self._config.workspace_dir
        self._workspace: Workspace | None = None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _require_id(self) -> str:
        if self._sandbox_id is None:
            raise RuntimeError("RemoteMicroVMSandbox.prepare() must be called before use")
        return quote(self._sandbox_id, safe="")

    def prepare(self, repo: str, ref: str) -> Workspace:
        """Provision a fresh remote microVM isolated for ``repo`` at ``ref``."""
        safe_repo = _validate_repo(repo)
        safe_ref = _validate_git_ref(ref)
        if self._sandbox_id is not None:
            self._destroy_remote_vm()

        payload = {
            "repo": safe_repo,
            "ref": safe_ref,
            "image": self._config.image,
            "workspace_dir": self._config.workspace_dir,
            "user": self._config.user,
            "cpu_limit": self._config.cpu_limit,
            "mem_limit": self._config.mem_limit,
            "pids_limit": self._config.pids_limit,
            "network_default": False,
            "read_only_root": True,
        }
        resp = self._client.post(
            f"{self._endpoint}/sandboxes",
            headers=self._headers(),
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()
        sandbox_id = _validate_sandbox_id(data.get("sandbox_id"))
        ws_dir = data.get("workspace_dir")
        if isinstance(ws_dir, str) and ws_dir.startswith("/"):
            self._workspace_dir = ws_dir
        self._sandbox_id = sandbox_id
        self._workspace = Workspace(repo=safe_repo, ref=safe_ref, volume=sandbox_id)
        return self._workspace

    def run(self, cmd: list[str], timeout: int, *, network: bool = False) -> RunResult:
        """Execute ``cmd`` inside the remote microVM (network off by default)."""
        sid = self._require_id()
        started = time.monotonic()
        try:
            resp = self._client.post(
                f"{self._endpoint}/sandboxes/{sid}/exec",
                headers=self._headers(),
                json={"cmd": cmd, "timeout": timeout, "network": network},
                timeout=float(timeout + 15),
            )
        except httpx.TimeoutException:
            return RunResult(
                stdout="",
                stderr="remote microVM execution timed out",
                exit_code=-1,
                duration=time.monotonic() - started,
                timed_out=True,
            )

        resp.raise_for_status()
        data = resp.json()
        raw_exit = data.get("exit_code")
        raw_dur = data.get("duration")
        return RunResult(
            stdout=str(data.get("stdout") or ""),
            stderr=str(data.get("stderr") or ""),
            exit_code=-1 if raw_exit is None else int(raw_exit),
            duration=(time.monotonic() - started) if raw_dur is None else float(raw_dur),
            timed_out=bool(data.get("timed_out", False)),
        )

    def read_file(self, path: str) -> bytes:
        """Read file bytes from the remote microVM workspace."""
        sid = self._require_id()
        safe_path = _sanitize_sandbox_path(path, workspace_dir=self._workspace_dir)
        resp = self._client.get(
            f"{self._endpoint}/sandboxes/{sid}/files",
            headers=self._headers(),
            params={"path": safe_path},
        )
        if resp.status_code == 404:
            raise FileNotFoundError(safe_path)
        resp.raise_for_status()
        data = resp.json()
        encoded = str(data.get("content_base64") or "")
        return base64.b64decode(encoded)

    def write_file(self, path: str, data: bytes) -> None:
        """Write file bytes into the remote microVM workspace."""
        sid = self._require_id()
        safe_path = _sanitize_sandbox_path(path, workspace_dir=self._workspace_dir)
        resp = self._client.put(
            f"{self._endpoint}/sandboxes/{sid}/files",
            headers=self._headers(),
            json={
                "path": safe_path,
                "content_base64": base64.b64encode(data).decode("ascii"),
            },
        )
        resp.raise_for_status()

    def _destroy_remote_vm(self) -> None:
        if self._sandbox_id is None:
            return
        sid = quote(self._sandbox_id, safe="")
        last_err: Exception | None = None
        for _attempt in range(2):
            try:
                resp = self._client.delete(
                    f"{self._endpoint}/sandboxes/{sid}",
                    headers=self._headers(),
                    timeout=_DESTROY_TIMEOUT,
                )
                if resp.status_code == 404 or resp.is_success:
                    self._sandbox_id = None
                    self._workspace = None
                    return
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                last_err = exc
        logger.warning(
            "Failed to destroy remote microVM %s cleanly: %s",
            self._sandbox_id,
            last_err,
        )

    def destroy(self) -> None:
        """Tear down the ephemeral remote microVM and close any owned HTTP pool."""
        try:
            self._destroy_remote_vm()
        finally:
            if self._owns_client:
                self._client.close()
