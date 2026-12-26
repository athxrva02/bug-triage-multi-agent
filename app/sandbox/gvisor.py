"""gVisor/Docker implementation of the :class:`Sandbox` interface.

Every run launches a *fresh* container under the ``runsc`` runtime, mounts the
per-sandbox workspace volume as the only writable persistent surface, waits with
a hard wall-clock timeout, collects output, and destroys the container. The
container hardening comes entirely from :func:`app.sandbox.config.build_run_kwargs`.

Safety relevance: this module runs untrusted third-party and generated code. Do
not add any code path that relaxes the kwargs from ``build_run_kwargs`` or that
mounts the Docker socket.
"""

from __future__ import annotations

import base64
import contextlib
import os
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import Any

import requests

from app.sandbox.config import SandboxConfig, build_run_kwargs
from app.sandbox.interface import RunResult, Workspace

_FILE_IO_TIMEOUT = 60
_B64_CHUNK_CHARS = 64_000
_DEFAULT_GIT_ENV: dict[str, str] = {
    "GIT_CONFIG_COUNT": "1",
    "GIT_CONFIG_KEY_0": "safe.directory",
    "GIT_CONFIG_VALUE_0": "*",
}


def _workspace_parent_dir() -> Path:
    """Return a host directory reachable by the Docker daemon for workspace bind mounts."""
    override = os.environ.get("SANDBOX_WORKSPACE_ROOT")
    if override:
        base = Path(override)
    elif sys.platform == "darwin":
        # Colima and Docker Desktop share $HOME into the Linux VM, whereas /var/folders may not be.
        base = Path.home() / ".cache" / "bug-triage-sbx"
    else:
        base = Path(tempfile.gettempdir()) / "bug-triage-sbx"
    base.mkdir(parents=True, exist_ok=True)
    return base


class GvisorSandbox:
    """A hardened, ephemeral sandbox backed by Docker + gVisor.

    The Docker client is injected so the lifecycle is unit-testable with a fake.
    In production, pass ``docker.from_env()``.
    """

    def __init__(
        self,
        config: SandboxConfig,
        docker_client: Any,
        *,
        run_id: str | None = None,
    ) -> None:
        self._config = config
        self._client = docker_client
        self._run_id = run_id or uuid.uuid4().hex[:12]
        self._volume_name = f"sbx-workspace-{self._run_id}"
        self._host_dir: Path | None = None
        self._workspace: Workspace | None = None

    def prepare(self, repo: str, ref: str) -> Workspace:
        """Create the isolated persistent workspace directory for ``repo`` at ``ref``.

        Creates a dedicated per-sandbox host directory with world-writable mode
        (``0777``) and bind-mounts it at ``config.workspace_dir`` for every
        ephemeral ``runsc`` container. This persists files cleanly across
        ephemeral containers (unlike Docker ``type=tmpfs`` volumes, which Linux
        unmounts and wipes when zero containers hold them) without ever running
        a root init container or relaxing rootfs read-only isolation.
        """
        parent = _workspace_parent_dir()
        ws_path = Path(tempfile.mkdtemp(prefix=f"sbx-ws-{self._run_id}-", dir=parent))
        ws_path.chmod(0o777)
        self._host_dir = ws_path
        self._volume_name = str(ws_path)
        self._workspace = Workspace(repo=repo, ref=ref, volume=self._volume_name)
        return self._workspace

    def _run_container(self, kwargs: dict[str, Any]) -> Any:
        try:
            return self._client.containers.run(self._config.image, **kwargs)
        except Exception as exc:
            if type(exc).__name__ == "ImageNotFound" and hasattr(self._client, "images"):
                self._client.images.pull(self._config.image)
                return self._client.containers.run(self._config.image, **kwargs)
            raise

    def run(
        self,
        cmd: list[str],
        timeout: int,
        *,
        network: bool = False,
        extra_env: dict[str, str] | None = None,
    ) -> RunResult:
        """Execute ``cmd`` in a fresh hardened container; destroy it afterwards."""
        merged_env = dict(self._config.env)
        if "GIT_CONFIG_COUNT" not in merged_env:
            merged_env.update(_DEFAULT_GIT_ENV)
        if extra_env:
            merged_env.update(extra_env)
        cfg = self._config.model_copy(update={"env": merged_env})
        kwargs = build_run_kwargs(cfg, cmd, workspace_volume=self._volume_name, network=network)
        started = time.monotonic()
        container = self._run_container(kwargs)
        timed_out = False
        try:
            result = container.wait(timeout=timeout)
            exit_code = int(result["StatusCode"])
        except (requests.exceptions.ReadTimeout, requests.exceptions.ConnectionError):
            timed_out = True
            exit_code = -1
            container.stop(timeout=5)
        finally:
            stdout = container.logs(stdout=True, stderr=False).decode("utf-8", "replace")
            stderr = container.logs(stdout=False, stderr=True).decode("utf-8", "replace")
            container.remove(force=True)

        return RunResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            duration=time.monotonic() - started,
            timed_out=timed_out,
        )

    def read_file(self, path: str) -> bytes:
        """Read a file from the mounted workspace volume inside a hardened container."""
        target = self._abs(path)
        res = self.run(
            ["sh", "-c", 'if [ ! -f "$1" ]; then exit 44; fi; base64 "$1"', "_", target],
            timeout=_FILE_IO_TIMEOUT,
        )
        if res.exit_code == 44:
            raise FileNotFoundError(path)
        if res.exit_code != 0:
            raise OSError(f"Failed to read {path!r} from sandbox: {res.stderr or res.stdout}")
        return base64.b64decode(res.stdout)

    def write_file(self, path: str, data: bytes) -> None:
        """Write a file into the mounted workspace volume inside a hardened container.

        Running inside an ephemeral hardened container guarantees tmpfs-backed
        Docker volumes are mounted, preserves executable bits when overwriting
        existing files, creates parent directories, and writes as ``config.user``.
        """
        target = self._abs(path)
        encoded = base64.b64encode(data).decode("ascii")
        if not encoded:
            res = self.run(
                ["sh", "-c", 'mkdir -p "$(dirname "$1")" && : > "$1"', "_", target],
                timeout=_FILE_IO_TIMEOUT,
            )
            if res.exit_code != 0:
                raise OSError(f"Failed to write {path!r}: {res.stderr or res.stdout}")
            return

        # Write in bounded base64 chunks via environment variable (avoids ARG_MAX).
        chunks = [
            encoded[i : i + _B64_CHUNK_CHARS] for i in range(0, len(encoded), _B64_CHUNK_CHARS)
        ]
        for idx, chunk in enumerate(chunks):
            redir = ">" if idx == 0 else ">>"
            script = f'mkdir -p "$(dirname "$1")" && printf %s "$_SBX_B64" | base64 -d {redir} "$1"'
            res = self.run(
                ["sh", "-c", script, "_", target],
                timeout=_FILE_IO_TIMEOUT,
                extra_env={"_SBX_B64": chunk},
            )
            if res.exit_code != 0:
                raise OSError(f"Failed to write {path!r}: {res.stderr or res.stdout}")

    def destroy(self) -> None:
        """Clean up all files inside the sandbox workspace and remove the host directory."""
        if self._host_dir is not None:
            if self._host_dir.exists() and any(self._host_dir.iterdir()):
                # Files created inside the container are owned by config.user (10001:10001),
                # so clear contents as 10001:10001 before removing the host directory.
                with contextlib.suppress(Exception):
                    self.run(
                        [
                            "sh",
                            "-c",
                            'find "$1" -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +',
                            "_",
                            self._config.workspace_dir,
                        ],
                        timeout=30,
                    )
            shutil.rmtree(self._host_dir, ignore_errors=True)
            self._host_dir = None
        self._workspace = None

    def _abs(self, path: str) -> str:
        p = PurePosixPath(path)
        if p.is_absolute():
            return str(p)
        return str(PurePosixPath(self._config.workspace_dir) / p)
