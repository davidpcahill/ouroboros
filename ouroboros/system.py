"""The facade the CLI drives: research rounds, genome evolution, and the autonomous loop."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Callable

from ouroboros import archive
from ouroboros.config import Config
from ouroboros.context import Context, build_context
from ouroboros.evolve import Evolver, GenerationResult
from ouroboros.monitor import Watchdog
from ouroboros.safety import BudgetExceeded, StopRequested
from ouroboros.swarm import RoundResult, run_round
from ouroboros.tasks import TaskSpec


@dataclass
class LoopReport:
    rounds: int = 0
    generations: int = 0
    stopped_because: str = ""


class Ouroboros:
    def __init__(self, cfg: Config, *, provider: str | None = None, sandbox: str | None = None, seed: int | None = None,
                 with_sandbox: bool = True) -> None:
        """``with_sandbox=False``: for commands that only use the database (see context.NoSandbox)."""
        self.cfg = cfg
        self.ctx: Context = build_context(cfg, provider=provider, sandbox_backend=sandbox, with_sandbox=with_sandbox)
        self.rng = random.Random(seed)
        self.evolver = Evolver(self.ctx, self.rng)
        self.watchdog = Watchdog(self.ctx)
        self.ctx.listeners.append(self.watchdog)
        # Rows left 'running' by a process that died (kill -9, OOM, closed terminal)
        # would otherwise show as live agents forever.
        gone = self.ctx.store.reconcile_abandoned()
        if any(gone.values()):
            self.ctx.emit("abandoned", "warn", rounds=gone["rounds"], experiments=gone["experiments"],
                          reason="their process is no longer running")

    def close(self, timeout: float | None = None) -> None:
        """``timeout``: on a forced exit, do not wait longer than this for a busy store."""
        self.ctx.store.close(timeout)

    # ---- task choice -----------------------------------------------------------------
    def task_stats(self) -> dict[str, tuple[int, float]]:
        out: dict[str, tuple[int, float]] = {}
        for t in self.ctx.research_tasks():
            rows = self.ctx.store.q(
                "SELECT best_before, best_after FROM rounds WHERE task=? AND status='done' AND mode LIKE '%:research'",
                (t.name,),
            )
            rewards = [max(0.0, t.gain(r["best_before"], r["best_after"])) for r in rows]
            out[t.name] = (len(rewards), sum(rewards) / len(rewards) if rewards else 0.0)
        return out

    def choose_task(self) -> TaskSpec:
        """UCB1 over tasks: favour tasks where recent rounds still make progress."""
        stats = self.task_stats()
        untried = [n for n, (c, _) in stats.items() if c == 0]
        if untried:
            return self.ctx.tasks[self.rng.choice(untried)]
        total = sum(c for c, _ in stats.values())
        best = max(stats, key=lambda n: stats[n][1] + 0.5 * math.sqrt(math.log(total + 1) / stats[n][0]))
        return self.ctx.tasks[best]

    # ---- entry points ----------------------------------------------------------------
    def baseline(self, task_names: list[str] | None = None) -> dict[str, float]:
        tasks = [self.ctx.tasks[n] for n in task_names] if task_names else self.ctx.research_tasks()
        return {t.name: archive.ensure_seed(self.ctx, t)["holdout_score"] for t in tasks}

    def research(self, task: str | None = None, *, rounds: int = 1, mode: str | None = None, workers: int | None = None,
                 turns: int | None = None, on_round: Callable[[RoundResult], None] | None = None) -> list[RoundResult]:
        out = []
        genome = self.evolver.active()
        for i in range(rounds):
            if i and self.ctx.kill.local is not None:
                break  # an in-process stop (fatal provider error, Ctrl-C): the CLI reports why
            spec = self.ctx.tasks[task] if task else self.choose_task()
            r = run_round(self.ctx, spec, genome, mode=mode or "swarm", workers=workers, turns=turns, rng=self.rng)
            out.append(r)
            if on_round:
                on_round(r)
        return out

    def evolve(self, generations: int = 1, on_generation: Callable[[GenerationResult], None] | None = None) -> list[GenerationResult]:
        out = []
        for i in range(generations):
            if i and self.ctx.kill.local is not None:
                break
            g = self.evolver.generation()
            out.append(g)
            if on_generation:
                on_generation(g)
        return out

    def loop(self, *, max_rounds: int | None = None, on_round: Callable[[RoundResult], None] | None = None,
             on_generation: Callable[[GenerationResult], None] | None = None) -> LoopReport:
        """Research forever (or until a limit), evolving the team every few rounds."""
        cfg, rep = self.cfg, LoopReport()
        limit = max_rounds or cfg.loop.max_rounds
        self.ctx.emit("loop_started", "info", max_rounds=limit)
        try:
            while limit is None or rep.rounds < limit:
                self.ctx.kill.check()
                r = self.research(rounds=1, on_round=on_round)[0]
                rep.rounds += 1
                if r.outcomes and all(o.stop_reason == "provider_error" for o in r.outcomes):
                    # Nothing can progress (bad key, model name, endpoint): stop instead of spinning.
                    rep.stopped_because = f"every researcher hit a provider error: {r.outcomes[0].error}"
                    break
                if cfg.evolution.enabled and rep.rounds % cfg.evolution.rounds_between_generations == 0:
                    self.evolve(1, on_generation)
                    rep.generations += 1
                if cfg.loop.interval_minutes and (limit is None or rep.rounds < limit):
                    self._sleep(cfg.loop.interval_minutes * 60)
            else:
                rep.stopped_because = "round limit reached"
        except StopRequested as e:
            rep.stopped_because = str(e)
        except BudgetExceeded as e:
            rep.stopped_because = str(e)
        except KeyboardInterrupt:
            rep.stopped_because = "interrupted"
        self.ctx.emit("loop_stopped", "info", reason=rep.stopped_because, rounds=rep.rounds, generations=rep.generations)
        return rep

    def _sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.ctx.kill.check()
            time.sleep(min(5.0, end - time.monotonic()) if end > time.monotonic() else 0)
