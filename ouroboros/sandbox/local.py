"""Local sandbox: the host interpreter, confined by the OS sandbox.

* macOS - seatbelt (``sandbox-exec``): no network, writes only in the working
  directory, no reads of the home directory, the database, or task evaluators.
* Linux - bubblewrap (``bwrap``) if installed: new network and pid namespaces, the
  same file visibility rules via mounts.
* Elsewhere it refuses to run unless ``sandbox.allow_unsafe_local`` is set.

Every run ends by killing what it started. bubblewrap's pid namespace does that
fully. On macOS there is no pid namespace: the process group is killed, then every
process still carrying this run's seatbelt profile (a child that called setsid()
leaves the group but not the sandbox) is stopped as soon as it is found, so it cannot
fork again, and killed once rescans find no more. That is best effort. Runs still going
when the process exits (a daemon thread's run never reaches its cleanup) are killed the
same way by :func:`kill_live_runs`, at exit and from the CLI's signal handlers.

A run's output is captured in files under a per-user directory that every run's
sandbox denies, so sandboxed code cannot read what another run printed.

Memory is not limited here; use the docker backend for hard memory/CPU limits.
"""

from __future__ import annotations

import atexit
import ctypes
import functools
import itertools
import os
import platform
import shutil
import signal
import stat
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from pathlib import Path

from ouroboros.config import SandboxConfig
from ouroboros.sandbox.base import NETWORK_DENIED_PATTERNS, CaptureFiles, ExecResult, SandboxUnavailable, read_capped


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


def seatbelt_profile(workdir: Path, network: bool, read_paths: list[Path], deny_read: list[Path],
                     marker: Path | None = None) -> str:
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
    # ...but not the directory itself: removing it and putting a symlink in its place
    # would point the host's next file operation, or the next run's write rule, elsewhere.
    rules.append(f"(deny file-write* (literal {_q(workdir)}))")
    if marker is not None:
        # A harmless grant unique to this run, so its processes can be told apart later.
        rules.append(f"(allow file-write-data (literal {_q(marker)}))")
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


_SANDBOX_FILTER_PATH = 1 | 0x40000000  # SANDBOX_FILTER_PATH | SANDBOX_CHECK_NO_REPORT


@functools.cache
def _libsystem() -> ctypes.CDLL | None:
    try:
        lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        # sandbox_check(pid, operation, filter type, ...): the path goes in the variadic part.
        lib.sandbox_check.restype = ctypes.c_int
        lib.sandbox_check.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.proc_listallpids.restype = ctypes.c_int
        lib.proc_listallpids.argtypes = [ctypes.c_void_p, ctypes.c_int]
    except (OSError, AttributeError):
        return None
    return lib


def kill_seatbelt_strays(marker: Path, probe: Path, *, cap_s: float = 2.0) -> int:
    """Kill every process still confined by the profile that grants writes to `marker`.

    A process cannot shed its seatbelt sandbox, so this finds children that left the
    process group with setsid(). Only this run's profile allows writing `marker` while
    denying `probe` (the directory that holds it); other runs, other sandboxed apps and
    unsandboxed processes never match.

    A chain that forks and exits at every step is gone before a kill reaches the pid that
    was listed, so each match is stopped at once (a stopped process cannot fork), and the
    process table is scanned again until two scans in a row find nothing new, for at most
    `cap_s` seconds. Then everything stopped is killed. Returns how many processes that
    was. Best effort: without the system calls it does nothing.
    """
    lib = _libsystem()
    if lib is None:
        return 0
    me = os.getpid()

    def ours(pid: int) -> bool:
        return (lib.sandbox_check(pid, None, 0) == 1
                and lib.sandbox_check(pid, b"file-write-data", _SANDBOX_FILTER_PATH, bytes(marker)) == 0
                and lib.sandbox_check(pid, b"file-write-data", _SANDBOX_FILTER_PATH, bytes(probe)) == 1)

    stopped: set[int] = set()
    quiet = 0
    deadline = time.monotonic() + cap_s
    try:
        while quiet < 2 and time.monotonic() < deadline:
            n = lib.proc_listallpids(None, 0)
            buf = (ctypes.c_int * (max(n, 0) + 256))()
            n = lib.proc_listallpids(buf, ctypes.sizeof(buf))
            found = False
            for pid in buf[: max(n, 0)]:
                if pid <= 1 or pid == me or pid in stopped or not ours(pid):
                    continue
                found = True  # even if it is gone by now: it may have forked first
                try:
                    os.kill(pid, signal.SIGSTOP)
                except OSError:
                    continue
                if ours(pid):
                    stopped.add(pid)
                else:  # the pid was reused by an unrelated process between the check and the signal
                    try:
                        os.kill(pid, signal.SIGCONT)
                    except OSError:
                        pass
            quiet = 0 if found else quiet + 1
    finally:
        for pid in stopped:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    return len(stopped)


# Runs in flight, so the process can kill them on its way out: token -> (owner pid,
# process, seatbelt marker). Reentrant, because a signal handler on the main thread may
# call kill_live_runs() while that thread is registering a run.
_live_lock = threading.RLock()
_live: dict[int, tuple[int, subprocess.Popen, Path | None]] = {}
_tokens = itertools.count(1)


def _register(proc: subprocess.Popen, marker: Path | None) -> int:
    with _live_lock:
        token = next(_tokens)
        _live[token] = (os.getpid(), proc, marker)
    return token


def _unregister(token: int) -> None:
    with _live_lock:
        _live.pop(token, None)


def kill_live_runs() -> int:
    """Kill every sandbox run this process still has going, and what each one started.

    For exit paths that skip a run's own cleanup: daemon threads never run their
    finally blocks, and a run started with start_new_session=True gets no signal from
    the terminal. Registered with atexit; the CLI also calls it from its SIGTERM/SIGHUP
    handlers. Safe to call more than once and from any thread. Returns how many runs it
    found.
    """
    me = os.getpid()
    with _live_lock:
        runs = [(proc, marker) for owner, proc, marker in _live.values() if owner == me]  # not a forked copy's
    for proc, marker in runs:
        if proc.returncode is None:  # not reaped yet, so the group id is still this run's
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                pass
        if marker is not None:
            try:
                kill_seatbelt_strays(marker, marker.parent)
            except Exception:  # never let cleanup on the way out raise
                pass
    return len(runs)


def _kill_at_exit() -> None:
    me = os.getpid()
    with _live_lock:
        markers = [m for owner, _, m in _live.values() if owner == me and m is not None]
    kill_live_runs()
    for m in markers:  # the runs' own cleanup never comes
        shutil.rmtree(m.parent, ignore_errors=True)


atexit.register(_kill_at_exit)


def capture_root() -> Path | None:
    """The per-user directory that holds every run's stdout/stderr capture files.

    Every sandbox profile denies it, so sandboxed code cannot read another run's output
    (a held-out grade's result line, say). None when it cannot be made private, and
    capture files then go to the host temp dir as before.
    """
    getuid = getattr(os, "getuid", None)
    if getuid is None:
        return None
    uid = getuid()
    root = Path(tempfile.gettempdir()).resolve() / f"ouro-capture-{uid}"
    try:
        root.mkdir(mode=0o700, exist_ok=True)
        st = os.lstat(root)
    except OSError:
        return None
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != uid or st.st_mode & 0o077:
        return None
    return root


class _Capture:
    """Like CaptureFiles, in a fresh directory under capture_root()."""

    def __init__(self, root: Path) -> None:
        self._dir = tempfile.TemporaryDirectory(prefix="run-", dir=root)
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

    def command(self, argv: list[str], workdir: Path, marker: Path | None = None) -> list[str]:
        if argv and argv[0] in ("python", "python3"):
            argv = [sys.executable, "-E", "-s", *argv[1:]]
        cap = capture_root()
        if self.mode == "seatbelt":
            deny = [*self.deny_read, *([cap] if cap else [])]
            profile = seatbelt_profile(workdir, self.cfg.network, self.cfg.read_paths, deny, marker)
            return ["sandbox-exec", "-p", profile, *argv]
        if self.mode == "bwrap":
            # bubblewrap already hides /tmp, where the capture directory usually is.
            hide = cap is not None and Path("/tmp") not in cap.parents
            deny = [*self.deny_read, *([cap] if hide else [])]
            return [*bwrap_args(workdir, self.cfg.network, self.cfg.read_paths, deny), *argv]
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
        if workdir.is_symlink():
            raise PermissionError(f"refusing to run in {workdir}: it is a symbolic link")
        workdir = workdir.resolve()
        root = capture_root()
        cap = _Capture(root) if root is not None else CaptureFiles()
        # Not a TemporaryDirectory: its finalizer deletes it at exit before kill_live_runs()
        # runs, and the stray check only matches while the marker exists.
        ids = tempfile.mkdtemp(prefix="ouro-sb-") if self.mode == "seatbelt" else None
        try:
            marker = None
            if ids is not None:
                marker = Path(ids).resolve() / "marker"
                marker.touch()
            cmd = self.command(argv, workdir, marker)
            start = time.monotonic()
            timed_out = False
            proc = subprocess.Popen(
                cmd,
                cwd=workdir,
                env=self._env(workdir),
                stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                stdout=cap.out,
                stderr=cap.err,
                start_new_session=True,
            )
            token = _register(proc, marker)
            try:
                proc.communicate(input=stdin.encode() if stdin is not None else None, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                # On every exit path, not only on timeout: a program that exits normally
                # can leave background children running. The group id stays reserved while
                # any member is alive, so this reaches only what this run started.
                try:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass
                    proc.wait()
                    if marker is not None:
                        kill_seatbelt_strays(marker, marker.parent)
                finally:
                    _unregister(token)
            out, err = cap.collect(self.cfg.max_output_chars)
        finally:
            cap.close()
            if ids is not None:
                shutil.rmtree(ids, ignore_errors=True)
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
