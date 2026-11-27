"""The outer loop: the system rewrites its own research team.

Each generation the improver proposes a changed genome (prompts, including its own,
strategy, effort, budgets). The candidate and its parent are benchmarked the same
way: research rounds that start from each benchmark task's *seed* program, scored by
the external grader on hidden held-out seeds. The candidate replaces its parent only
if its mean normalised gain is higher by at least ``min_improvement`` (and, when
``require_approval`` is on, only after a human approves it).
"""

from __future__ import annotations

import json
import random
import statistics
from dataclasses import dataclass

from ouroboros.agents import roles
from ouroboros.context import Context
from ouroboros.genome import Genome, diff, initial
from ouroboros.safety import Budget
from ouroboros.swarm import run_round
from ouroboros.util import Trace, new_id, truncate


@dataclass
class GenerationResult:
    parent: str
    child: str | None
    parent_fitness: float | None
    child_fitness: float | None
    status: str  # promoted | rejected | awaiting_approval | no_proposal
    changes: list[str]
    rationale: str = ""


class Evolver:
    def __init__(self, ctx: Context, rng: random.Random | None = None) -> None:
        self.ctx = ctx
        self.rng = rng or random.Random()

    # ---- genome store --------------------------------------------------------------
    def load(self, gid: str) -> Genome:
        row = self.ctx.store.one("SELECT body FROM genomes WHERE id=?", (gid,))
        if row is None:
            raise KeyError(f"no genome {gid}")
        return Genome.model_validate_json(row["body"])

    def active(self) -> Genome:
        rows = self.ctx.store.genome_rows("active")
        if rows:
            return Genome.model_validate_json(rows[-1]["body"])
        g = initial(self.ctx.cfg)
        self.ctx.store.save_genome(g, "active")
        self._write(g)
        return g

    def _write(self, g: Genome) -> None:
        d = self.ctx.data_dir / "genomes"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{g.id}.json").write_text(g.model_dump_json(indent=2))

    def fitness(self, gid: str) -> float | None:
        rows = self.ctx.store.genome_evals(gid)
        return statistics.fmean(r["gain"] for r in rows) if rows else None

    # ---- benchmark -----------------------------------------------------------------
    def evaluate(self, g: Genome) -> float:
        """Benchmark a genome: research rounds from each task's seed, scored on holdout."""
        cfg = self.ctx.cfg.evolution
        gains = []
        for task in self.ctx.benchmark_tasks():
            for _ in range(cfg.eval_repeats):
                r = run_round(
                    self.ctx, task, g, mode=cfg.mode, workers=min(g.workers, cfg.eval_workers),
                    turns=min(g.researcher_turns, cfg.eval_turns), from_seed=True, purpose=f"benchmark:{g.id}", rng=self.rng,
                )
                found = r.best_found(task)
                gain = max(0.0, task.gain(r.seed_score, found)) if found is not None else 0.0
                self.ctx.store.add_genome_eval(g.id, task.name, gain, found, r.seed_score, r.round_id)
                self.ctx.emit("genome_eval", "info", r.round_id, genome=g.id, task=task.name, gain=round(gain, 4), score=found)
                gains.append(gain)
        return statistics.fmean(gains) if gains else 0.0

    # ---- improver ------------------------------------------------------------------
    def improver_brief(self, parent: Genome) -> str:
        st = self.ctx.store
        lines = [
            "# Improve the research team",
            "The genome below configures every agent on the team. It is benchmarked by running research rounds "
            "from each benchmark task's seed program; the external grader scores the best program found on "
            "hidden held-out seeds, and fitness is the mean normalised gain over the seed.",
            "",
            "## Current genome",
            f"<genome>{parent.to_json()}</genome>",
            f"Fitness: {self.fitness(parent.id)}",
            "",
            "## Benchmark results for the current genome",
        ]
        for r in st.genome_evals(parent.id)[-12:]:
            lines.append(f"- {r['task']}: gain {r['gain']:.4f} (score {r['score']}, seed {r['baseline']})")
        hist = st.genome_rows()
        if len(hist) > 1:
            lines += ["", "## Earlier genome changes and how they did"]
            for h in hist[-12:]:
                f = self.fitness(h["id"])
                lines.append(f"- {h['id']} (gen {h['generation']}, {h['status']}, fitness {f if f is None else round(f, 4)}): "
                             f"{truncate(h['rationale'] or '', 400)}")
        exps = st.q("SELECT * FROM experiments WHERE genome_id=? AND status='done' ORDER BY id DESC LIMIT 16", (parent.id,))
        if exps:
            lines += ["", "## Recent experiments by this genome"] + roles.experiment_digest(exps, 16)
            reasons: dict[str, int] = {}
            for e in exps:
                reasons[e["stop_reason"]] = reasons.get(e["stop_reason"], 0) + 1
            lines.append("Stop reasons: " + ", ".join(f"{k}={v}" for k, v in sorted(reasons.items())))
        syn = st.q("SELECT * FROM findings WHERE kind='synthesis' ORDER BY id DESC LIMIT 3")
        if syn:
            lines += ["", "## Latest round syntheses"] + [truncate(s["body"], 1500) for s in syn]
        tool_use = st.q(
            "SELECT json_extract(data,'$.tools') AS tools FROM events WHERE kind='turn' AND experiment_id IN "
            "(SELECT id FROM experiments WHERE genome_id=?) ORDER BY id DESC LIMIT 400", (parent.id,)
        )
        counts: dict[str, int] = {}
        for row in tool_use:
            for t in json.loads(row["tools"] or "[]"):
                counts[t] = counts.get(t, 0) + 1
        if counts:
            lines.append("Tool use (recent turns): " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])))
        cfg = self.ctx.cfg
        lines += [
            "",
            "## Limits",
            f"researcher_turns in [3, {cfg.research.max_turns}], workers in [1, {cfg.swarm.max_workers}], "
            f"explore_rate in [0, 1]. During benchmarking, turns are capped at {cfg.evolution.eval_turns} and workers "
            f"at {cfg.evolution.eval_workers}. The reviewer, grader, tools and sandbox are outside the genome.",
            "",
            "Propose one focused change with propose_genome.",
        ]
        return "\n".join(lines)

    def propose(self, parent: Genome) -> Genome | None:
        d = self.ctx.data_dir / "runs" / "improver"
        d.mkdir(parents=True, exist_ok=True)
        child, res = roles.improve(
            self.ctx, parent, self.improver_brief(parent), budget=Budget(0.0, parent=self.ctx.budget, name="improver"),
            trace=Trace(d / f"{new_id()}.jsonl", self.ctx.redact),
        )
        if child is None:
            self.ctx.emit("improver_failed", "warn", stop_reason=res.stop_reason, error=res.error)
        return child

    # ---- one generation --------------------------------------------------------------
    def generation(self) -> GenerationResult:
        ctx, cfg = self.ctx, self.ctx.cfg.evolution
        parent = self.active()
        if self.fitness(parent.id) is None:
            ctx.emit("genome_benchmark", "info", genome=parent.id, role="parent")
            self.evaluate(parent)
        pf = self.fitness(parent.id)
        child = self.propose(parent)
        if child is None:
            return GenerationResult(parent.id, None, pf, None, "no_proposal", [])
        changes = diff(parent, child)
        ctx.store.save_genome(child, "candidate")
        self._write(child)
        ctx.emit("genome_proposed", "info", genome=child.id, parent=parent.id, changes=changes, rationale=truncate(child.rationale, 800))
        self.evaluate(child)
        cf = self.fitness(child.id) or 0.0
        better = cf > (pf or 0.0) + cfg.min_improvement  # strict: a tie never replaces the parent
        if not better:
            status = "rejected"
            ctx.store.set_genome_status(child.id, status)
        elif cfg.require_approval:
            status = "awaiting_approval"
            ctx.store.set_genome_status(child.id, status)
            ctx.emit("genome_awaiting_approval", "alert", genome=child.id, fitness=cf, parent_fitness=pf)
        else:
            status = "promoted"
            self._promote(child, parent.id)
        ctx.emit("genome_" + status, "info", genome=child.id, parent=parent.id, fitness=cf, parent_fitness=pf, changes=changes)
        ctx.git_commit(f"generation {child.generation}: {child.id} {status} (fitness {cf:.4f} vs {pf if pf is None else round(pf, 4)})")
        return GenerationResult(parent.id, child.id, pf, cf, status, changes, child.rationale)

    def _promote(self, g: Genome, previous: str | None) -> None:
        with self.ctx.store.tx() as c:
            c.execute("UPDATE genomes SET status='retired' WHERE status='active'")
            c.execute("UPDATE genomes SET status='active' WHERE id=?", (g.id,))
        self.ctx.store.set_meta("previous_active", previous or "")

    # ---- human controls --------------------------------------------------------------
    def approve(self, gid: str) -> None:
        g = self.load(gid)
        self._promote(g, self.active().id)
        self.ctx.emit("genome_approved", "info", genome=gid, by="human")
        self.ctx.git_commit(f"human approved genome {gid}")

    def reject(self, gid: str) -> None:
        self.ctx.store.set_genome_status(gid, "rejected")
        self.ctx.emit("genome_rejected", "info", genome=gid, by="human")

    def rollback(self, gid: str | None = None) -> Genome:
        """Make ``gid`` (default: the parent of the active genome) the active genome."""
        cur = self.active()
        target = gid or cur.parent_id
        if not target:
            raise ValueError("the active genome has no parent to roll back to")
        g = self.load(target)
        self._promote(g, cur.id)
        self.ctx.emit("genome_rollback", "alert", genome=g.id, previous=cur.id, by="human")
        self.ctx.git_commit(f"rollback to genome {g.id}")
        return g
