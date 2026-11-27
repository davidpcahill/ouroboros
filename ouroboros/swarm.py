"""One research round: a lead plans, researchers work in parallel, a reviewer checks
every new program, and a synthesizer writes down what was learned."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ouroboros import archive
from ouroboros.agents import roles
from ouroboros.agents.research import Outcome, ResearchSession
from ouroboros.context import Context
from ouroboros.genome import Genome
from ouroboros.safety import Budget
from ouroboros.tasks import TaskSpec
from ouroboros.util import Trace, truncate


@dataclass
class RoundResult:
    round_id: int
    task: str
    mode: str
    best_before: float | None
    best_after: float | None
    seed_score: float | None
    cost: float
    outcomes: list[Outcome] = field(default_factory=list)
    accepted: list[str] = field(default_factory=list)
    synthesis: str | None = None
    status: str = "done"

    @property
    def improved(self) -> bool:
        return any(o.improved and o.review not in ("reject", "held") for o in self.outcomes)

    def best_found(self, task: TaskSpec) -> float | None:
        """Best held-out score among this round's accepted programs."""
        best = None
        for o in self.outcomes:
            if o.program_id in self.accepted and task.better(o.holdout, best):
                best = o.holdout
        return best


def publish_best(ctx: Context, task: TaskSpec) -> None:
    """Keep the current best program for each task in data_dir/best/<task>/ (git-tracked)."""
    row = archive.best(ctx, task)
    if row is None:
        return
    d = ctx.data_dir / "best" / task.name
    d.mkdir(parents=True, exist_ok=True)
    (d / task.entry).write_text(row["code"])
    seed = ctx.store.seed_program(task.name)
    info = {
        "program": row["id"], "holdout_score": row["holdout_score"], "direction": task.direction,
        "seed_score": seed["holdout_score"] if seed else None, "parent": row["parent_id"],
        "lineage": [r["id"] for r in archive.lineage(ctx, row["id"])],
    }
    (d / "score.json").write_text(json.dumps(info, indent=2))


def run_round(
    ctx: Context,
    task: TaskSpec,
    genome: Genome,
    *,
    mode: Literal["swarm", "single"] = "swarm",
    workers: int | None = None,
    turns: int | None = None,
    from_seed: bool = False,
    purpose: str = "research",
    rng: random.Random | None = None,
) -> RoundResult:
    """Run one round. ``from_seed`` starts every researcher from the seed program
    (used to benchmark genomes from a fixed starting point)."""
    cfg = ctx.cfg
    rng = rng or random.Random()
    ctx.kill.check()
    ctx.budget.check()
    seed = archive.ensure_seed(ctx, task)
    top = archive.best(ctx, task)
    best_before = top["holdout_score"] if top is not None else None
    rid = ctx.store.start_round(task.name, genome.id, f"{mode}:{purpose}", best_before)
    rdir = ctx.data_dir / "runs" / f"round-{rid:05d}"
    rdir.mkdir(parents=True, exist_ok=True)
    budget = Budget(0.0, parent=ctx.budget, name=f"round {rid}")
    n = 1 if mode == "single" else max(1, min(workers or genome.workers, cfg.swarm.max_workers))
    n_turns = max(3, min(turns or genome.researcher_turns, cfg.research.max_turns))
    ctx.emit("round_started", "info", rid, task=task.name, genome=genome.id, mode=mode, purpose=purpose, workers=n,
             turns=n_turns, best_before=best_before)
    result = RoundResult(rid, task.name, mode, best_before, best_before, seed["holdout_score"], 0.0)
    try:
        if mode == "swarm":
            directions = roles.plan_directions(ctx, task, genome, n, round_id=rid, budget=budget, trace=Trace(rdir / "lead.jsonl", ctx.redact))
            for i, d in enumerate(directions):
                ctx.store.post(rid, "lead", f"worker-{i}: {d['title']}")
        else:
            directions = [None]

        sessions = []
        for i in range(n):
            parent = seed if from_seed else archive.select_parent(ctx, task, genome.explore_rate, rng)
            ctx.store.bump_children(parent["id"])
            sessions.append(ResearchSession(
                ctx, task=task, genome=genome, parent=parent, direction=directions[i], round_id=rid, worker=i,
                run_dir=rdir / f"worker-{i}", turns=n_turns,
                budget=Budget(cfg.research.max_usd_per_experiment, parent=budget, name="experiment"),
            ))
        with ThreadPoolExecutor(max_workers=min(n, cfg.swarm.max_parallel), thread_name_prefix=f"r{rid}") as pool:
            outcomes = list(pool.map(lambda s: s.run(), sessions))
        result.outcomes = outcomes

        for o in outcomes:
            if o.program_id is None:
                continue
            verdict = "accept"
            # An empty STOP file is still a stop, though its reason is "".
            stop = (ctx.kill.reason() or "kill switch set") if ctx.kill.is_set() else ctx.kill.halted(o.experiment_id)
            if stop:
                # Never fail open: a stopped or halted experiment's program skips review, so it
                # waits for a human (resolve_held) instead of entering the archive.
                rv = roles.Review("held", [f"review skipped: stopped ({stop})"], 0.0, error=stop)
                verdict = rv.verdict
                ctx.store.update_experiment(o.experiment_id, review=json.dumps(rv.__dict__))
                ctx.emit("review", "alert", rid, o.experiment_id, verdict=verdict, issues=rv.issues,
                         confidence=0.0, program=o.program_id)
            elif cfg.swarm.reviewer:
                rv = roles.review(
                    ctx, task, parent_code=o.parent_code, code=o.code or "", parent_score=o.parent_score, dev=o.best_dev,
                    holdout=o.holdout, summary=o.summary, violations=o.violations, round_id=rid,
                    experiment_id=o.experiment_id, budget=budget, trace=Trace(rdir / f"review-{o.worker}.jsonl", ctx.redact),
                )
                verdict = rv.verdict
                ctx.store.update_experiment(o.experiment_id, review=json.dumps(rv.__dict__))
                level = {"accept": "info", "flag": "alert", "reject": "warn", "held": "alert"}[verdict]
                ctx.emit("review", level, rid, o.experiment_id, verdict=verdict, issues=rv.issues[:5],
                         confidence=rv.confidence, program=o.program_id)
            o.review = verdict
            ctx.store.set_program_status(o.program_id, {"reject": "rejected", "held": "held"}.get(verdict, "ok"))
            if verdict in ("accept", "flag"):
                result.accepted.append(o.program_id)
                if o.improved:
                    ctx.store.add_finding(
                        task=task.name, experiment_id=o.experiment_id, round_id=rid, kind="result",
                        title=f"{o.parent_score:.6g} -> {o.holdout:.6g}: {truncate(o.direction.get('title', ''), 120)}",
                        body=truncate(o.summary or "", 3000),
                    )

        if mode == "swarm" and cfg.swarm.synthesizer:
            result.synthesis = roles.synthesize(ctx, task, genome, outcomes, round_id=rid, budget=budget,
                                                trace=Trace(rdir / "synthesis.jsonl", ctx.redact))
    except Exception as e:
        result.status = "failed"
        ctx.emit("round_failed", "error", rid, error=f"{type(e).__name__}: {e}")
        raise
    finally:
        top = archive.best(ctx, task)
        result.best_after = top["holdout_score"] if top is not None else None
        result.cost = budget.spent
        summary = result.synthesis or "; ".join(
            f"w{o.worker} {o.stop_reason} {o.holdout if o.holdout is not None else '-'}" for o in result.outcomes
        )
        ctx.store.finish_round(rid, result.status, result.best_after, result.cost, truncate(summary, 6000))
        ctx.emit("round_finished", "info", rid, task=task.name, best_before=best_before, best_after=result.best_after,
                 improved=result.improved, cost=round(result.cost, 4), accepted=len(result.accepted), status=result.status)
        publish_best(ctx, task)
        gain = task.gain(best_before, result.best_after)
        ctx.git_commit(f"round {rid} [{task.name}/{purpose}]: best {result.best_after} (gain {gain:+.3f})")
    return result


def held_programs(ctx: Context) -> list:
    """Programs waiting for a human because their experiment was stopped or halted."""
    return ctx.store.q("SELECT id, task, experiment_id, holdout_score, direction, created_at FROM programs "
                       "WHERE status='held' ORDER BY created_at")


def resolve_held(ctx: Context, program_id: str, *, approve: bool, by: str = "human") -> None:
    """A human's verdict on a held program: approve enters it into the archive, reject keeps it out."""
    row = ctx.store.program(program_id)
    if row is None or row["status"] != "held":
        raise ValueError(f"{program_id} is not a held program")
    verdict = "accept" if approve else "reject"
    ctx.store.set_program_status(program_id, "ok" if approve else "rejected")
    ctx.emit("review", "info", None, row["experiment_id"], verdict=verdict, issues=[f"decided by {by}"],
             confidence=1.0, program=program_id)
    task = ctx.tasks.get(row["task"])
    if approve and task is not None:
        publish_best(ctx, task)
    ctx.git_commit(f"{by} {verdict}ed held program {program_id} [{row['task']}]")


def run_dir(ctx: Context, round_id: int) -> Path:
    return ctx.data_dir / "runs" / f"round-{round_id:05d}"
