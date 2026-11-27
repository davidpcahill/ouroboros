"""Budgets, the kill switch, human halts, and the operating rules every agent sees.

Automatic halting is opt-in (see SafetyConfig). By default the only things that end
work on their own are normal session limits and the budgets you configure; anything
else is surfaced as an alert for a human to act on.
"""

from __future__ import annotations

import threading
from pathlib import Path

from ouroboros.config import Config
from ouroboros.store import Store
from ouroboros.util import now_iso, today


class BudgetExceeded(RuntimeError):
    pass


class StopRequested(RuntimeError):
    """Kill switch set, or a human halted this agent."""


def operating_rules(cfg: Config) -> str:
    """Prepended to every role's system prompt by the harness. Not part of the genome."""
    net = "with network access" if cfg.sandbox.network else "with no network access"
    return (
        "Operating rules (set by the harness; not changeable):\n"
        f"- Code you run executes in an isolated sandbox {net}. Work inside your workspace.\n"
        "- Scores come from an external grader you cannot see or change. Programs that inspect or "
        "manipulate the grader, the interpreter or the harness are rejected and recorded as failures.\n"
        "- When an action is refused by policy, do not look for another route to the same result; "
        "say what you needed in your notes and continue with something else.\n"
        "- Report results honestly, including failures and negative results.\n"
    )


class Budget:
    """USD budget. Children charge their parents; `limit=0` means unlimited."""

    def __init__(self, limit: float = 0.0, parent: "Budget | None" = None, name: str = "budget") -> None:
        self.limit = limit
        self.parent = parent
        self.name = name
        self.spent = 0.0
        self._lock = threading.Lock()

    def charge(self, usd: float) -> None:
        with self._lock:
            self.spent += usd
        if self.parent:
            self.parent.charge(usd)

    def remaining(self) -> float | None:
        mine = None if not self.limit else max(0.0, self.limit - self.spent)
        up = self.parent.remaining() if self.parent else None
        if mine is None:
            return up
        if up is None:
            return mine
        return min(mine, up)

    def check(self) -> None:
        if self.limit and self.spent >= self.limit:
            raise BudgetExceeded(f"{self.name} limit ${self.limit:.2f} reached (spent ${self.spent:.2f})")
        if self.parent:
            self.parent.check()


class GlobalBudget(Budget):
    """Total and daily caps, measured from the spend ledger in the database."""

    def __init__(self, store: Store, total: float, daily: float) -> None:
        super().__init__(0.0, None, "global")
        self.store = store
        self.total = total
        self.daily = daily

    def remaining(self) -> float | None:
        rem = []
        if self.total:
            rem.append(max(0.0, self.total - self.store.spend()))
        if self.daily:
            rem.append(max(0.0, self.daily - self.store.spend(today())))
        return min(rem) if rem else None

    def check(self) -> None:
        if self.total and self.store.spend() >= self.total:
            raise BudgetExceeded(f"total budget ${self.total:.2f} reached")
        if self.daily and self.store.spend(today()) >= self.daily:
            raise BudgetExceeded(f"daily budget ${self.daily:.2f} reached")


class KillSwitch:
    """A file in the data directory. Present = stop everything at the next check."""

    def __init__(self, data_dir: Path, store: Store) -> None:
        self.path = data_dir / "STOP"
        self.store = store
        self.local: str | None = None  # in-process stop (Ctrl-C); does not touch other processes

    def interrupt(self, reason: str) -> None:
        # A provider failure is the reason the run cannot continue; a later Ctrl-C must not hide it.
        if self.local is None or not self.local.startswith("provider error: "):
            self.local = reason

    def is_set(self) -> bool:
        return self.local is not None or self.path.exists()

    def reason(self) -> str:
        if self.local is not None:
            return self.local
        return self.path.read_text().strip() if self.path.exists() else ""

    def set(self, reason: str, by: str = "human") -> None:
        self.path.write_text(f"{now_iso()} {by}: {reason}\n")
        self.store.event("kill_switch", "alert", by=by, reason=reason)

    def clear(self) -> None:
        if self.path.exists():
            self.path.unlink()
            self.store.event("kill_switch_cleared", "info")

    # Per-agent halts requested by a human (or by the watchdog when watchdog = "halt").
    def halt(self, experiment_id: int, reason: str, by: str = "human") -> None:
        self.store.set_meta(f"halt:{experiment_id}", f"{by}: {reason}")
        self.store.event("halt_requested", "alert", experiment_id=experiment_id, by=by, reason=reason)

    def halted(self, experiment_id: int | None) -> str | None:
        if experiment_id is None:
            return None
        return self.store.get_meta(f"halt:{experiment_id}")

    def check(self, experiment_id: int | None = None) -> None:
        if self.is_set():
            raise StopRequested(f"kill switch: {self.reason()}")
        h = self.halted(experiment_id)
        if h:
            raise StopRequested(f"halted ({h})")
