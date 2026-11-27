"""Local sandbox: the host interpreter, confined by the OS sandbox.

* macOS - seatbelt (``sandbox-exec``): no network, writes only in the working
  directory, no reads of the home directory, the database, or task evaluators.
* Linux - bubblewrap (``bwrap``) if installed: new network and pid namespaces, the
  same file visibility rules via mounts.
* Elsewhere it refuses to run unless ``sandbox.allow_unsafe_local`` is set.

Memory is not limited here; use the docker backend for hard memory/CPU limits.
"""

from __future__ import annotations

import os
import platform
import shutil
import signal
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

from ouroboros.config import SandboxConfig
from ouroboros.sandbox.base import NETWORK_DENIED_PATTERNS, CaptureFiles, ExecResult, SandboxUnavailable


def _q(p: Path | str) -> str:
    return '"' + str(p).replace("\\", "\\\\").replace('"', '\\"') + '"'


def python_read_roots() -> list[Path]:
    roots = {Path(sys.prefix), Path(sys.base_prefix), Path(sys.exec_prefix), Path(sys.base_exec_prefix)}
    roots.add(Path(os.path.realpath(sys.executable)).parent.parent)
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        p = sysconfig.get_paths().get(key)
        if p:
            roots.add(Path(p))
    return sorted({r.resolve() for r in roots if r.exists()})


def seatbelt_profile(workdir: Path, network: bool, read_paths: list[Path], deny_read: list[Path]) -> str:
    home = Path.home().resolve()
    allow_read = [*python_read_roots(), *[p.resolve() for p in read_paths]]
    rules = ["(version 1)", "(allow default)"]
    if not network:
        rules.append("(deny network*)")
    rules.append("(deny file-write*)")
    rules.append(
        '(allow file-write* (literal "/dev/null") (literal "/dev/zero") (regex #"^/dev/tty") (regex #"^/dev/fd/"))'
    )
    rules.append(f"(deny file-read-data (subpath {_q(home)}))")
    if allow_read:
        rules.append("(allow file-read-data " + " ".join(f"(subpath {_q(p)})" for p in allow_read) + ")")
    for p in deny_read:
        rules.append(f"(deny file-read-data file-write* (subpath {_q(p.resolve())}))")
    # Last rule wins: the working directory is always readable and writable.
    rules.append(f"(allow file-read-data file-write* (subpath {_q(workdir)}))")
    return "".join(rules)


def bwrap_args(workdir: Path, network: bool, read_paths: list[Path], deny_read: list[Path]) -> list[str]:
    home = Path.home().resolve()
    args = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]
    args += ["--unshare-pid", "--die-with-parent", "--new-session"]
    if not network:
        args.append("--unshare-net")
    if home.exists():
        args += ["--tmpfs", str(home)]
    for p in [*python_read_roots(), *[r.resolve() for r in read_paths]]:
        if home in p.parents or p == home:
            args += ["--ro-bind", str(p), str(p)]
    for p in deny_read:
        p = p.resolve()
        if p.exists() and p.is_dir():
            args += ["--tmpfs", str(p)]
        elif p.exists():
            args += ["--ro-bind", "/dev/null", str(p)]
    args += ["--bind", str(workdir), str(workdir), "--chdir", str(workdir)]
    return args


def detect_mode() -> str:
    system = platform.system()
    if system == "Darwin" and shutil.which("sandbox-exec"):
        return "seatbelt"
    if system == "Linux" and shutil.which("bwrap"):
        return "bwrap"
    return "none"


class LocalSandbox:
    name = "local"

    def __init__(self, cfg: SandboxConfig, deny_read: list[Path] | None = None, mode: str | None = None) -> None:
        self.cfg = cfg
        self.network = cfg.network
        self.deny_read = list(deny_read or [])
        self.mode = mode or detect_mode()
        if self.mode == "none" and not cfg.allow_unsafe_local:
            raise SandboxUnavailable(
                "no OS sandbox found (sandbox-exec on macOS, bwrap on Linux) and docker is unavailable; "
                "install one, or set sandbox.allow_unsafe_local = true to run without isolation"
            )
        self.isolation = {
            "seatbelt": "macOS seatbelt (no network, confined file access)" if not cfg.network else "macOS seatbelt (network on)",
            "bwrap": "bubblewrap namespaces",
            "none": "NONE (allow_unsafe_local)",
        }[self.mode]

    def _env(self, workdir: Path) -> dict[str, str]:
        tmp = workdir / ".tmp"
        tmp.mkdir(exist_ok=True)
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": str(workdir),
            "TMPDIR": str(tmp),
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONHASHSEED": "0",
            "MPLBACKEND": "Agg",
        }
        if self.cfg.network:
            for k in self.cfg.env_passthrough:
                if k in os.environ:
                    env[k] = os.environ[k]
        return env

    def command(self, argv: list[str], workdir: Path) -> list[str]:
        if argv and argv[0] in ("python", "python3"):
            argv = [sys.executable, "-E", "-s", *argv[1:]]
        if self.mode == "seatbelt":
            profile = seatbelt_profile(workdir, self.cfg.network, self.cfg.read_paths, self.deny_read)
            return ["sandbox-exec", "-p", profile, *argv]
        if self.mode == "bwrap":
            return [*bwrap_args(workdir, self.cfg.network, self.cfg.read_paths, self.deny_read), *argv]
        return argv

    def run(
        self,
        argv: list[str],
        workdir: Path,
        *,
        timeout_s: int,
        stdin: str | None = None,
        image: str | None = None,
    ) -> ExecResult:
        workdir = workdir.resolve()
        cmd = self.command(argv, workdir)
        cap = CaptureFiles()
        start = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=workdir,
                env=self._env(workdir),
                stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                stdout=cap.out,
                stderr=cap.err,
                start_new_session=True,
            )
            try:
                proc.communicate(input=stdin.encode() if stdin is not None else None, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            out, err = cap.collect(self.cfg.max_output_chars)
        finally:
            cap.close()
        return ExecResult(
            exit_code=proc.returncode if not timed_out else -9,
            stdout=out,
            stderr=err,
            timed_out=timed_out,
            duration_s=time.monotonic() - start,
            network_blocked=(not self.cfg.network) and bool(NETWORK_DENIED_PATTERNS.search(err)),
        )

    def build_environment(self, packages: list[str], dockerfile: str | None = None) -> str:
        raise SandboxUnavailable("installing packages needs the docker backend (sandbox.backend = 'docker')")
