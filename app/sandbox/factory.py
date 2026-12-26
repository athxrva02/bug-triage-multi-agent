"""Build a :class:`Sandbox` factory from typed :class:`SandboxSettings`.

Supports three explicit backends without ever silently falling back from gVisor
to ``runc``:

- ``gvisor`` (default): Docker + gVisor ``runsc`` runtime (Linux or macOS Colima
  with ``runsc`` installed inside the VM).
- ``remote_microvm``: OS-agnostic remote Firecracker/gVisor microVM service over
  HTTPS (zero local Docker dependency; works on macOS, Windows, and Linux).
- ``docker_vm``: explicit opt-in restricted strictly to macOS/Windows local
  desktop Docker VMs (never permitted on Linux or remote ``DOCKER_HOST``), where
  every container hardening flag remains enforced inside the desktop hypervisor.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from typing import Any

from app.config.settings import SandboxSettings
from app.sandbox.config import SandboxConfig
from app.sandbox.gvisor import GvisorSandbox
from app.sandbox.interface import Sandbox
from app.sandbox.remote import RemoteMicroVMSandbox

_DESKTOP_VM_PLATFORMS = frozenset({"darwin", "win32"})


def _assert_desktop_vm_host() -> None:
    if sys.platform not in _DESKTOP_VM_PLATFORMS:
        raise RuntimeError(
            "sandbox.backend='docker_vm' is only permitted on macOS/Windows desktop Docker VMs. "
            "On Linux, use 'gvisor' or 'remote_microvm' (never host runc)."
        )
    docker_host = os.environ.get("DOCKER_HOST", "")
    if docker_host.startswith(("ssh://", "tcp://")):
        raise RuntimeError(
            "sandbox.backend='docker_vm' cannot be used with a remote DOCKER_HOST "
            "(target may be a native Linux host without VM isolation)."
        )


def _verify_gvisor_if_inspectable(client: Any) -> None:
    info_fn = getattr(client, "info", None)
    if not callable(info_fn):
        return
    info = info_fn()
    if isinstance(info, dict) and "Runtimes" in info:
        runtimes = info.get("Runtimes") or {}
        if "runsc" not in runtimes:
            raise RuntimeError(
                "gVisor ('runsc') runtime is not registered in Docker. "
                "Refusing to fall back to 'runc'."
            )


def build_sandbox_factory(
    settings: SandboxSettings,
    *,
    docker_client: Any | None = None,
) -> Callable[[], Sandbox]:
    """Return a zero-arg factory that creates one isolated ``Sandbox`` per run."""
    if settings.backend == "remote_microvm":
        if not settings.remote_endpoint:
            raise ValueError("sandbox.backend='remote_microvm' requires sandbox.remote_endpoint")
        api_key = settings.resolve_remote_api_key()
        if settings.remote_api_key_env and not api_key:
            raise ValueError(
                "sandbox.backend='remote_microvm' requires credential from environment "
                f"variable {settings.remote_api_key_env!r}"
            )
        cfg = SandboxConfig(
            runtime=None,
            image=settings.image,
            cpu_limit=settings.cpu_limit,
            mem_limit=settings.mem_limit,
            pids_limit=settings.pids_limit,
            timeout_seconds=settings.timeout_seconds,
        )
        endpoint = settings.remote_endpoint

        def remote_factory() -> Sandbox:
            return RemoteMicroVMSandbox(endpoint=endpoint, api_key=api_key, config=cfg)

        return remote_factory

    if settings.backend == "gvisor":
        if settings.runtime != "runsc":
            raise ValueError(
                f"sandbox.backend='gvisor' requires runtime='runsc', got {settings.runtime!r}"
            )
        cfg = SandboxConfig(
            runtime=settings.runtime,
            image=settings.image,
            cpu_limit=settings.cpu_limit,
            mem_limit=settings.mem_limit,
            pids_limit=settings.pids_limit,
            timeout_seconds=settings.timeout_seconds,
        )
    elif settings.backend == "docker_vm":
        _assert_desktop_vm_host()
        cfg = SandboxConfig(
            runtime=None,
            image=settings.image,
            cpu_limit=settings.cpu_limit,
            mem_limit=settings.mem_limit,
            pids_limit=settings.pids_limit,
            timeout_seconds=settings.timeout_seconds,
        )
    else:  # pragma: no cover - Literal guards this
        raise ValueError(f"unsupported sandbox backend: {settings.backend!r}")

    require_runsc = settings.backend == "gvisor"

    def docker_factory() -> Sandbox:
        import docker  # local import so remote_microvm works without Docker installed

        client = docker_client or docker.from_env()
        if require_runsc:
            _verify_gvisor_if_inspectable(client)
        return GvisorSandbox(cfg, client)

    return docker_factory
