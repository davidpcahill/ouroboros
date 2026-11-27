"""The program archive: every accepted program with its holdout score and lineage.

Parent selection follows the open-ended pattern used by Darwin-Goedel-Machine-style
systems: usually exploit the best program, otherwise sample in proportion to
rank-normalised score divided by how often a program has already been built on,
so neglected but decent branches still get explored.
"""

from __future__ import annotations

import math
import random
import sqlite3

from ouroboros.context import Context
from ouroboros.tasks import TaskSpec
from ouroboros.util import new_id, sha


class TaskBroken(RuntimeError):
    pass


def ensure_seed(ctx: Context, task: TaskSpec) -> sqlite3.Row:
    """Grade the task's seed program on holdout seeds once; it is the baseline."""
    row = ctx.store.seed_program(task.name)
    if row is not None:
        return row
    code = task.seed_code
    grade = ctx.grader.grade(task, code, "holdout")
    if not grade.ok:
        raise TaskBroken(f"seed program for task {task.name!r} failed grading: {grade.error}\n{grade.output_tail}")
    pid = new_id("p-")
    # Grading takes seconds, so another process may have added the seed meanwhile:
    # check again and insert under one write lock, so a task has exactly one baseline.
    with ctx.store.tx():
        row = ctx.store.seed_program(task.name)
        if row is not None:
            return row
        ctx.store.add_program(
            id=pid, task=task.name, parent_id=None, experiment_id=None, code=code, code_hash=sha(code),
            dev_score=None, holdout_score=grade.score, metrics="{}", status="seed", direction="seed",
        )
    ctx.emit("baseline", "info", task=task.name, score=grade.score)
    return ctx.store.program(pid)


def ranked(ctx: Context, task: TaskSpec) -> list[sqlite3.Row]:
    rows = ctx.store.programs(task.name)
    reverse = task.direction == "maximize"
    return sorted(rows, key=lambda r: r["holdout_score"], reverse=reverse)


def best(ctx: Context, task: TaskSpec) -> sqlite3.Row | None:
    rows = ranked(ctx, task)
    return rows[0] if rows else None


def select_parent(ctx: Context, task: TaskSpec, explore_rate: float, rng: random.Random) -> sqlite3.Row:
    rows = ranked(ctx, task)
    if not rows:
        return ensure_seed(ctx, task)
    if len(rows) == 1 or rng.random() >= explore_rate:
        return rows[0]
    n = len(rows)
    weights = []
    for i, r in enumerate(rows):
        quality = 1.0 - i / (n - 1)  # 1 for the best, 0 for the worst
        weights.append((1.0 / (1.0 + math.exp(-10.0 * (quality - 0.5)))) / (1.0 + (r["children"] or 0)))
    return rng.choices(rows, weights=weights, k=1)[0]


def lineage(ctx: Context, pid: str, limit: int = 20) -> list[sqlite3.Row]:
    out = []
    cur = ctx.store.program(pid)
    while cur is not None and len(out) < limit:
        out.append(cur)
        cur = ctx.store.program(cur["parent_id"]) if cur["parent_id"] else None
    return out
