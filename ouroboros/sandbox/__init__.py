"""Sandboxed code execution."""

from __future__ import annotations

from pathlib import Path

from ouroboros.config import SandboxConfig
from ouroboros.sandbox.base import ExecResult, Sandbox, SandboxUnavailable
from ouroboros.sandbox.docker import DockerSandbox, docker_available
from ouroboros.sandbox.local import LocalSandbox

__all__ = ["DockerSandbox", "ExecResult", "LocalSandbox", "Sandbox", "SandboxUnavailable", "make_sandbox"]


def make_sandbox(cfg: SandboxConfig, deny_read: list[Path], backend: str | None = None) -> Sandbox:
    """`deny_read`: paths sandboxed code must never see (database, task evaluators)."""
    backend = backend or cfg.backend
    if backend in ("auto", "docker"):
        if docker_available():
            return DockerSandbox(cfg, check=False)
        if backend == "docker":
            raise SandboxUnavailable("sandbox.backend = 'docker' but the docker daemon is not reachable")
    return LocalSandbox(cfg, deny_read=deny_read)
