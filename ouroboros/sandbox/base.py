"""Sandbox interface: run a command inside an isolated working directory."""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

NETWORK_DENIED_PATTERNS = re.compile(
    r"Network is unreachable|Temporary failure in name resolution|Name or service not known|"
    r"nodename nor servname|Could not resolve host|No address associated|"
    r"Failed to establish a new connection|"
    r"(?:socket|connect)[\s\S]{0,400}Operation not permitted",
    re.I,
)


@dataclass
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_s: float
    network_blocked: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


class SandboxUnavailable(RuntimeError):
    pass


class Sandbox(Protocol):
    name: str
    isolation: str
    network: bool

    def run(
        self,
        argv: list[str],
        workdir: Path,
        *,
        timeout_s: int,
        stdin: str | None = None,
        image: str | None = None,
    ) -> ExecResult: ...

    def build_environment(self, packages: list[str], dockerfile: str | None = None) -> str: ...


def read_capped(path: Path, limit: int) -> str:
    """Read a capture file without loading gigabytes of runaway output into memory."""
    size = path.stat().st_size
    with path.open("rb") as fh:
        if size <= limit * 4:
            data = fh.read().decode("utf-8", "replace")
        else:
            head = fh.read(limit * 2).decode("utf-8", "replace")
            fh.seek(max(0, size - limit * 2))
            tail = fh.read().decode("utf-8", "replace")
            data = f"{head}\n... [{size - limit * 4} bytes omitted] ...\n{tail}"
    return data


class CaptureFiles:
    """Temp files for child stdout/stderr, outside the sandboxed working directory."""

    def __init__(self) -> None:
        self._dir = tempfile.TemporaryDirectory(prefix="ouro-cap-")
        base = Path(self._dir.name)
        self.out_path = base / "stdout"
        self.err_path = base / "stderr"
        self.out = self.out_path.open("wb")
        self.err = self.err_path.open("wb")

    def collect(self, limit: int) -> tuple[str, str]:
        self.out.close()
        self.err.close()
        return read_capped(self.out_path, limit), read_capped(self.err_path, limit)

    def close(self) -> None:
        for fh in (self.out, self.err):
            if not fh.closed:
                fh.close()
        self._dir.cleanup()


PACKAGE_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9,._-]+\])?((==|>=|<=|~=|!=|<|>)[A-Za-z0-9.*+!-]+(,(==|>=|<=|~=|!=|<|>)[A-Za-z0-9.*+!-]+)*)?$"
)


def validate_packages(packages: list[str], max_packages: int) -> list[str]:
    if len(packages) > max_packages:
        raise ValueError(f"at most {max_packages} packages")
    bad = [p for p in packages if not PACKAGE_RE.match(p.strip())]
    if bad:
        raise ValueError(f"invalid package specifiers: {bad} (use names like 'numpy' or 'torch==2.5.1')")
    return sorted({p.strip() for p in packages})
