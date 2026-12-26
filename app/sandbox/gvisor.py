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
import time
import uuid
from pathlib import PurePosixPath
from typing import Any

import requests

from app.sandbox.config import SandboxConfig, build_run_kwargs
from app.sandbox.interface import RunResult, Workspace

_FILE_IO_TIMEOUT = 60
_B64_CHUNK_CHARS = 64_000
_ANCHOR_CMD = ["sh", "-c", "trap 'exit 0' TERM INT; while :; do sleep 3600; done"]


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
        self._workspace: Workspace | None = None
        self._anchor: Any | None = None

    def prepare(self, repo: str, ref: str) -> Workspace:
        """Create the isolated workspace volume for ``repo`` at ``ref``.

        Provisions a size-capped tmpfs-backed Docker volume owned by the
        unprivileged sandbox user (``config.user``, mode ``0755``) so non-root
        gVisor containers can write strictly inside the workspace without
        running any root init container or relaxing rootfs read-only isolation.

        Also starts a minimal, hardened sleep-only anchor container holding the
        volume mounted for the lifetime of the sandbox. Docker unmounts (and
        destroys) ``type=tmpfs`` local volumes when the active container count
        drops to zero; the anchor keeps the mount alive across ephemeral
        ``run()`` containers until :meth:`destroy` tears both down.
        """
        uid, gid = self._parse_user_ids()
        try:
            self._client.volumes.create(
                name=self._volume_name,
                driver="local",
                driver_opts={
                    "type": "tmpfs",
                    "device": "tmpfs",
                    "o": f"size=2g,uid={uid},gid={gid},mode=0755",
                },
            )
        except Exception:
            self._client.volumes.create(name=self._volume_name)

        anchor_kwargs = build_run_kwargs(
            self._config,
            _ANCHOR_CMD,
            workspace_volume=self._volume_name,
            network=False,
        )
        anchor_kwargs["labels"] = {
            "sbx.role": "workspace-anchor",
            "sbx.run_id": self._run_id,
        }
        try:
            self._anchor = self._run_container(anchor_kwargs)
        except Exception:
            if hasattr(self._client.containers, "list"):
                with contextlib.suppress(Exception):
                    for stale in self._client.containers.list(
                        all=True, filters={"label": f"sbx.run_id={self._run_id}"}
                    ):
                        stale.remove(force=True)
            self.destroy()
            raise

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
        cfg = (
            self._config.model_copy(update={"env": {**self._config.env, **extra_env}})
            if extra_env
            else self._config
        )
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
        """Remove the anchor container and workspace volume."""
        if self._anchor is not None:
            with contextlib.suppress(Exception):
                self._anchor.remove(force=True)
            self._anchor = None
        try:
            self._client.volumes.get(self._volume_name).remove(force=True)
        except AttributeError:
            # Fake/minimal clients may hand back the created volume directly.
            for vol in getattr(self._client.volumes, "created", []):
                if vol.name == self._volume_name:
                    vol.remove(force=True)
        self._workspace = None

    def _parse_user_ids(self) -> tuple[int, int]:
        parts = self._config.user.split(":", 1)
        try:
            uid = int(parts[0])
            gid = int(parts[1]) if len(parts) == 2 else uid
            return uid, gid
        except ValueError:
            return 0, 0

    def _abs(self, path: str) -> str:
        p = PurePosixPath(path)
        if p.is_absolute():
            return str(p)
        return str(PurePosixPath(self._config.workspace_dir) / p)
