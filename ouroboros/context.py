"""Shared runtime context: everything a round, agent or tool needs."""

from __future__ import annotations

import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ouroboros.config import Config
from ouroboros.grader import Grader
from ouroboros.llm import ProviderPool, WebOptions
from ouroboros.safety import GlobalBudget, KillSwitch
from ouroboros.sandbox import Sandbox, make_sandbox
from ouroboros.sandbox.base import ExecResult, SandboxUnavailable
from ouroboros.store import Store
from ouroboros.tasks import TaskSpec, discover_tasks
from ouroboros.util import Redactor


@dataclass
class Context:
    cfg: Config
    store: Store
    sandbox: Sandbox
    grader: Grader
    providers: ProviderPool
    kill: KillSwitch
    budget: GlobalBudget
    tasks: dict[str, TaskSpec]
    redact: Redactor
    listeners: list[Callable[[dict], None]] = field(default_factory=list)
    _emitted: set[str] = field(default_factory=set, repr=False)
    _emitted_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def data_dir(self) -> Path:
        return self.cfg.data_dir

    def emit(self, kind: str, level: str = "info", round_id: int | None = None, experiment_id: int | None = None, **data: Any) -> None:
        eid = self.store.event(kind, level, round_id=round_id, experiment_id=experiment_id, **data)
        ev = {"id": eid, "kind": kind, "level": level, "round_id": round_id, "experiment_id": experiment_id, "data": data}
        for fn in list(self.listeners):
            try:
                fn(ev)
            except Exception as e:  # a broken listener must not break research
                self.store.event("listener_error", "error", error=str(e))

    def emit_once(self, key: str, kind: str, level: str = "info", **data: Any) -> bool:
        """Emit an event only the first time ``key`` is seen in this process."""
        with self._emitted_lock:
            if key in self._emitted:
                return False
            self._emitted.add(key)
        self.emit(kind, level, **data)
        return True

    def web_mode(self, provider_name: str) -> str:
        mode = self.cfg.research.web
        if mode == "server" and provider_name not in ("anthropic", "claude-cli"):
            return "host"
        return mode

    def server_web(self, provider_name: str) -> WebOptions | None:
        if self.web_mode(provider_name) != "server":
            return None
        return WebOptions(allowed_domains=list(self.cfg.research.web_allowed_domains), max_uses=self.cfg.research.web_max_uses)

    def research_tasks(self) -> list[TaskSpec]:
        names = self.cfg.research.tasks or sorted(self.tasks)
        missing = [n for n in names if n not in self.tasks]
        if missing:
            raise KeyError(f"unknown tasks {missing}; known: {sorted(self.tasks)}")
        return [self.tasks[n] for n in names]

    def benchmark_tasks(self) -> list[TaskSpec]:
        names = self.cfg.evolution.benchmark_tasks or [t.name for t in self.research_tasks()]
        return [self.tasks[n] for n in names]

    def git_commit(self, message: str) -> None:
        if not self.cfg.git:
            return
        d = self.data_dir
        try:
            if not (d / ".git").exists():
                subprocess.run(["git", "init", "-q"], cwd=d, check=True, capture_output=True)
                (d / ".gitignore").write_text("*.db\n*.db-*\nevals/\nSTOP\n**/.tmp/\n__pycache__/\n")
            subprocess.run(["git", "add", "-A"], cwd=d, check=True, capture_output=True)
            subprocess.run(
                ["git", "-c", "user.name=ouroboros", "-c", "user.email=ouroboros@localhost", "commit", "-q", "-m", message],
                cwd=d,
                capture_output=True,
            )
        except (OSError, subprocess.CalledProcessError) as e:
            self.store.event("git_error", "warn", error=str(e))


class NoSandbox:
    """The sandbox of a context built for a command that only reads or updates the
    database (held, approve-program, approve, reject, rollback, best). Building a real
    one would probe Docker, and fail when ``sandbox.backend = "docker"`` and the daemon
    is down, though these commands never run code."""

    name = "none"
    isolation = "none"
    network = False

    def run(self, argv: list[str], workdir: Path, *, timeout_s: int, stdin: str | None = None,
            image: str | None = None) -> ExecResult:
        raise SandboxUnavailable("this command was started without a sandbox and cannot run code")

    def build_environment(self, packages: list[str], dockerfile: str | None = None) -> str:
        raise SandboxUnavailable("this command was started without a sandbox and cannot build environments")


def build_context(cfg: Config, *, provider: str | None = None, sandbox_backend: str | None = None,
                  with_sandbox: bool = True) -> Context:
    """``with_sandbox=False`` installs a NoSandbox, for commands that never run code."""
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    store = Store(cfg.data_dir / "ouroboros.db")
    tasks = discover_tasks(cfg.research.task_dirs)
    # Sandboxed code must never read the database, the evaluators, or other grading dirs.
    deny = [cfg.data_dir / "ouroboros.db", cfg.data_dir / "ouroboros.db-wal", cfg.data_dir / "ouroboros.db-shm",
            cfg.data_dir / "evals", *[t.path for t in tasks.values()]]
    sandbox: Sandbox = make_sandbox(cfg.sandbox, deny_read=deny, backend=sandbox_backend) if with_sandbox else NoSandbox()
    grader = Grader(store, sandbox, cfg.data_dir / "evals", integrity_mode=cfg.safety.integrity, holdout_n=cfg.research.holdout_seeds)
    redact = Redactor(cfg.sandbox.env_passthrough + [cfg.research.google_api_key_env])
    return Context(
        cfg=cfg,
        store=store,
        sandbox=sandbox,
        grader=grader,
        providers=ProviderPool(cfg.llm, override_provider=provider),
        kill=KillSwitch(cfg.data_dir, store),
        budget=GlobalBudget(store, cfg.budget.max_total_usd, cfg.budget.max_daily_usd),
        tasks=tasks,
        redact=redact,
    )
