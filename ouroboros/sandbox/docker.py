"""Docker sandbox via the docker CLI (no SDK dependency).

Hardened by default: no network, non-root user, read-only root filesystem with a
tmpfs /tmp, all capabilities dropped, no-new-privileges, pids/memory/CPU limits.
Only the working directory (and configured read_paths, read-only) is mounted, so
task evaluators and the database are invisible to sandboxed code. HOME and TMPDIR
point at ``/work/.tmp``, inside the working directory, so caches and temp files a
grading run's ``prepare`` leaves are deleted with it before the solution starts.
``sandbox.runtime`` picks another OCI runtime, e.g. gVisor's ``runsc``.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from ouroboros.config import SandboxConfig
from ouroboros.sandbox.base import (
    NETWORK_DENIED_PATTERNS,
    CaptureFiles,
    ExecResult,
    SandboxUnavailable,
    validate_packages,
)
from ouroboros.util import new_id, sha

WORK_TMP = "/work/.tmp"  # HOME and TMPDIR inside the container


def docker_available() -> bool:
    try:
        r = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"], capture_output=True, timeout=10)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0


class DockerSandbox:
    name = "docker"

    def __init__(self, cfg: SandboxConfig, check: bool = True) -> None:
        if check and not docker_available():
            raise SandboxUnavailable("docker daemon not reachable")
        self.cfg = cfg
        self.network = cfg.network
        self.runtime = getattr(cfg, "runtime", None) or None  # e.g. "runsc" (gVisor)
        self.isolation = "docker " + ("hardened" if cfg.harden else "default") + (", network on" if cfg.network else ", no network")
        if self.runtime:
            self.isolation += f", runtime {self.runtime}"
        self._build_lock = threading.Lock()

    def command(self, argv: list[str], workdir: Path, name: str, image: str | None, interactive: bool) -> list[str]:
        c = self.cfg
        cmd = ["docker", "run", "--rm", "--name", name]
        if interactive:
            cmd.append("-i")
        if self.runtime:
            cmd += ["--runtime", str(self.runtime)]
        cmd += ["--network", "bridge" if c.network else "none"]
        cmd += ["--memory", c.memory, "--memory-swap", c.memory, "--cpus", str(c.cpus)]
        cmd += ["-v", f"{workdir}:/work:rw", "-w", "/work"]
        for k, v in {
            # In the working directory, not the tmpfs /tmp: a grading run deletes what is
            # here after prepare(), and the run's /tmp would outlive that.
            "HOME": WORK_TMP,
            "TMPDIR": WORK_TMP,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONHASHSEED": "0",
            "MPLBACKEND": "Agg",
        }.items():
            cmd += ["-e", f"{k}={v}"]
        if c.harden:
            uid = os.getuid() if hasattr(os, "getuid") else 65534
            gid = os.getgid() if hasattr(os, "getgid") else 65534
            if uid == 0:
                uid = gid = 65534
            cmd += ["--pids-limit", str(c.pids_limit), "--read-only", "--tmpfs", f"/tmp:rw,exec,size={c.tmpfs_size}"]
            cmd += ["--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", f"{uid}:{gid}"]
        for p in c.read_paths:
            cmd += ["-v", f"{p.resolve()}:/data/{p.name}:ro"]
        if c.gpus:
            cmd += ["--gpus", c.gpus]
        if c.network:
            # `-e NAME` copies the value from this process's env; it never appears in argv.
            for k in c.env_passthrough:
                if k in os.environ:
                    cmd += ["-e", k]
        cmd.append(image or c.image)
        cmd += ["python" if a == "python3" else a for a in argv]
        return cmd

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
        try:
            (workdir / ".tmp").mkdir(exist_ok=True)  # WORK_TMP, made by the owner of the directory
        except OSError:
            pass  # Python falls back to /tmp for temp files
        name = f"ouro-{new_id()}"
        cmd = self.command(argv, workdir, name, image, interactive=stdin is not None)
        cap = CaptureFiles()
        start = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                stdout=cap.out,
                stderr=cap.err,
            )
            try:
                proc.communicate(input=stdin.encode() if stdin is not None else None, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                subprocess.run(["docker", "kill", name], capture_output=True, timeout=30)
                proc.kill()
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
        """Build (or reuse) an image. Network is available during the build only."""
        if dockerfile is None:
            pkgs = validate_packages(packages, self.cfg.max_packages)
            if not pkgs:
                return self.cfg.image
            dockerfile = (
                f"FROM {self.cfg.image}\n"
                f"RUN pip install --no-cache-dir {' '.join(pkgs)}\n"
            )
        tag = f"ouroboros-env:{sha(dockerfile)}"
        with self._build_lock:
            exists = subprocess.run(["docker", "image", "inspect", tag], capture_output=True, timeout=30)
            if exists.returncode == 0:
                return tag
            with tempfile.TemporaryDirectory(prefix="ouro-build-") as d:
                Path(d, "Dockerfile").write_text(dockerfile)
                r = subprocess.run(
                    ["docker", "build", "-t", tag, d], capture_output=True, text=True, timeout=3600
                )
            if r.returncode != 0:
                tail = (r.stderr or r.stdout)[-3000:]
                raise RuntimeError(f"image build failed:\n{tail}")
        return tag
