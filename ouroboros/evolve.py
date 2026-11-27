"""The outer loop: the system rewrites its own research team.

Each generation the improver proposes a changed genome (prompts, including its own,
strategy, effort, budgets). The candidate and its parent are benchmarked the same
way: research rounds that start from each benchmark task's *seed* program, scored by
the external grader on hidden held-out seeds. The candidate replaces its parent only
if its fitness is higher by at least ``min_improvement`` (and, when
``require_approval`` is on, only after a human approves it).

Fitness is the mean normalised gain over *complete* benchmark samples (every task and
repeat finished) taken under the current evaluation settings. With
``rebenchmark_parent`` the parent is measured again every generation, so its mean
regresses toward its true value instead of staying at the lucky sample that won.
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
    status: str  # promoted | rejected | awaiting_approval | incomplete | no_proposal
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
        return self.ctx.store.genome_fitness(gid, self.eval_settings())[0]

    def eval_settings(self) -> str:
        """Fingerprint of everything that changes what a benchmark measures. Samples taken
        under other settings are not comparable, so fitness ignores them."""
        cfg, ev = self.ctx.cfg, self.ctx.cfg.evolution
        override = getattr(self.ctx.providers, "override", None)
        models = {}
        for role in ("lead", "researcher", "reviewer", "synthesizer"):
            rc = cfg.llm.roles.get(role)
            provider = override or (rc.provider if rc and rc.provider else cfg.llm.provider)
            models[role] = f"{provider}:{'mock' if provider == 'mock' else (rc.model if rc and rc.model else cfg.llm.model)}"
        return json.dumps({
            "tasks": [t.name for t in self.ctx.benchmark_tasks()], "mode": ev.mode, "eval_turns": ev.eval_turns,
            "eval_workers": ev.eval_workers, "eval_repeats": ev.eval_repeats, "holdout_seeds": cfg.research.holdout_seeds,
            "max_turns": cfg.research.max_turns, "max_workers": cfg.swarm.max_workers, "max_wall_s": cfg.research.max_wall_s,
            "max_usd_per_experiment": cfg.research.max_usd_per_experiment, "reviewer": cfg.swarm.reviewer,
            "web": cfg.research.web, "sandbox": [getattr(self.ctx.sandbox, "name", ""), cfg.sandbox.image, cfg.sandbox.network],
            "models": models,
        }, sort_keys=True)

    # ---- benchmark -----------------------------------------------------------------
    def evaluate(self, g: Genome) -> float | None:
        """Benchmark a genome once (one sample): research rounds from each task's seed,
        scored on holdout. Returns the sample's mean gain, or None if it could not be
        completed. Only complete samples count toward fitness."""
        ctx, cfg = self.ctx, self.ctx.cfg.evolution
        sample, settings = new_id("s-"), self.eval_settings()
        gains = []
        for task in ctx.benchmark_tasks():
            for _ in range(cfg.eval_repeats):
                r = run_round(
                    ctx, task, g, mode=cfg.mode, workers=min(g.workers, cfg.eval_workers),
                    turns=min(g.researcher_turns, cfg.eval_turns), from_seed=True, purpose=f"benchmark:{g.id}", rng=self.rng,
                )
                # A kill switch or budget cap that hit during the round cut it short: not a measurement.
                ctx.kill.check()
                ctx.budget.check()
                lost = _lost_researcher(r.outcomes)
                if lost:
                    # A lost researcher (a halt, or a provider outage or crash before it measured
                    # anything) leaves fewer tries than the other samples had, so the round scores
                    # low for reasons that are not the genome's. Fitness is a mean, so one such
                    # sample of the re-benchmarked parent could let a worse child win; a dropped
                    # sample only costs its spend (the parent keeps its fitness, the child is
                    # "incomplete"). Repeated drops raise an alert (see _note_incomplete).
                    ctx.emit("genome_eval_incomplete", "warn", r.round_id, genome=g.id, sample=sample, reason=lost)
                    self._note_incomplete(g, lost, r.round_id)
                    return None
                found = r.best_found(task)
                gain = max(0.0, task.gain(r.seed_score, found)) if found is not None else 0.0
                ctx.store.add_genome_eval(g.id, task.name, gain, found, r.seed_score, r.round_id, sample=sample, settings=settings)
                ctx.emit("genome_eval", "info", r.round_id, genome=g.id, task=task.name, gain=round(gain, 4), score=found, sample=sample)
                gains.append(gain)
        if not gains:
            return None
        ctx.store.complete_genome_sample(sample)
        for key in (_STREAK, _STREAK + g.id):
            if ctx.store.get_meta(key) not in (None, "0"):
                ctx.store.set_meta(key, "0")
        return statistics.fmean(gains)

    def _note_incomplete(self, g: Genome, lost: str, round_id: int | None) -> None:
        """Count dropped samples in a row, for this genome and for the whole evolution, and
        raise an alert on every STALL_AFTER-th one: a provider that keeps losing a researcher
        would otherwise re-run benchmarks every generation and measure nothing, with only a
        warning in the log. This only alerts; stopping is left to a human."""
        st = self.ctx.store
        counts = []
        for key in (_STREAK + g.id, _STREAK):
            raw = st.get_meta(key)
            n = (int(raw) if raw and raw.isdigit() else 0) + 1
            st.set_meta(key, str(n))
            counts.append(n)
        mine, overall = counts
        if mine % STALL_AFTER and overall % STALL_AFTER:
            return
        scope = "this genome" if mine >= overall else "any genome"
        self.ctx.emit("evolution_stalled", "alert", round_id, genome=g.id, incomplete=mine, incomplete_overall=overall,
                      reason=f"{max(mine, overall)} incomplete benchmark samples in a row ({scope}): {lost}", cause=lost)

    def _benchmark(self, g: Genome, role: str) -> float | None:
        self.ctx.emit("genome_benchmark", "info", genome=g.id, role=role)
        return self.evaluate(g)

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
        for r in st.genome_evals(parent.id, self.eval_settings())[-12:]:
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
        measured = False
        if self.fitness(parent.id) is None:
            self._benchmark(parent, "parent")
            measured = True
            if self.fitness(parent.id) is None:
                return GenerationResult(parent.id, None, None, None, "incomplete", [])
        child = self.propose(parent)
        if child is None:
            return GenerationResult(parent.id, None, self.fitness(parent.id), None, "no_proposal", [])
        changes = diff(parent, child)
        ctx.store.save_genome(child, "candidate")
        self._write(child)
        ctx.emit("genome_proposed", "info", genome=child.id, parent=parent.id, changes=changes, rationale=truncate(child.rationale, 800))
        if self._benchmark(child, "child") is not None and cfg.rebenchmark_parent and not measured:
            # A fresh parent sample next to every child: the winning sample of a promotion
            # is biased upward, and averaging in new samples removes that bias over time.
            self._benchmark(parent, "parent")
        pf, cf = self.fitness(parent.id), self.fitness(child.id)
        if pf is None or cf is None:
            status = "incomplete"  # nothing to compare; the parent stays
            ctx.store.set_genome_status(child.id, status)
        elif not cf > pf + cfg.min_improvement:  # strict: a tie never replaces the parent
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
        ctx.git_commit(f"generation {child.generation}: {child.id} {status} (fitness {_r(cf)} vs {_r(pf)})")
        return GenerationResult(parent.id, child.id, pf, cf, status, changes, child.rationale)

    def _promote(self, g: Genome, previous: str | None) -> None:
        with self.ctx.store.tx() as c:
            c.execute("UPDATE genomes SET status='retired' WHERE status='active'")
            c.execute("UPDATE genomes SET status='active' WHERE id=?", (g.id,))
        self.ctx.store.set_meta("previous_active", previous or "")

    # ---- human controls --------------------------------------------------------------
    def approve(self, gid: str) -> None:
        g = self.load(gid)
        cur = self.active()
        if cur.id == g.id:
            return
        self._promote(g, cur.id)
        self.ctx.emit("genome_approved", "info", genome=gid, by="human")
        self.ctx.git_commit(f"human approved genome {gid}")

    def reject(self, gid: str) -> None:
        """Reject a genome. Rejecting the active genome first rolls back to the genome
        that was active before it (or its parent), so the evolved team is never lost."""
        g = self.load(gid)
        if g.id == self.active().id:
            try:
                self.rollback()
            except ValueError:
                raise ValueError(f"{gid} is the active genome and there is no earlier genome to fall back to") from None
        self.ctx.store.set_genome_status(g.id, "rejected")
        self.ctx.emit("genome_rejected", "info", genome=gid, by="human")
        self.ctx.git_commit(f"human rejected genome {gid}")

    def rollback(self, gid: str | None = None) -> Genome:
        """Make ``gid`` the active genome. Default: the genome that was active before the
        current one (undoing the last promotion or approval), else the current one's nearest
        ancestor. Genomes the human rejected are skipped; with none left, ValueError."""
        cur = self.active()
        target = gid
        if not target:
            # A genome the human rejected is never brought back without naming it.
            prev = self.ctx.store.get_meta("previous_active")
            if prev and prev != cur.id and self._status(prev) not in (None, "rejected"):
                target = prev
            else:
                target = self._unrejected_ancestor(cur)
        if not target:
            raise ValueError("the active genome has no earlier genome to roll back to")
        g = self.load(target)
        # Nothing is known about what was active before ``g``, so a further rollback goes to its parent.
        self._promote(g, None)
        self.ctx.emit("genome_rollback", "alert", genome=g.id, previous=cur.id, by="human")
        self.ctx.git_commit(f"rollback to genome {g.id}")
        return g

    def _status(self, gid: str) -> str | None:
        row = self.ctx.store.one("SELECT status FROM genomes WHERE id=?", (gid,))
        return row["status"] if row is not None else None

    def _unrejected_ancestor(self, g: Genome) -> str | None:
        """The nearest ancestor of ``g`` that the human has not rejected."""
        seen = {g.id}
        pid = g.parent_id
        while pid and pid not in seen:
            seen.add(pid)
            status = self._status(pid)
            if status is None:
                return None
            if status != "rejected":
                return pid
            pid = self.load(pid).parent_id
        return None


def _r(v: float | None) -> str:
    return "-" if v is None else f"{v:.4f}"


# Dropped benchmark samples in a row before an "evolution_stalled" alert (and again on
# every further STALL_AFTER-th). Counters live in the meta table under these keys.
STALL_AFTER = 3
_STREAK = "incomplete_samples:"

# Stop reasons that mean a benchmark researcher was lost for reasons outside the genome.
_NOT_MEASURED = {
    "stopped": "a benchmark experiment was halted",
    "provider_error": "a benchmark researcher hit a provider error",
    "crashed": "a benchmark researcher crashed",
}


def _measured(o: object) -> bool:
    """The researcher evaluated something or submitted a program before it ended."""
    return bool(getattr(o, "evals", 0)) or getattr(o, "program_id", None) is not None


def _lost_researcher(outcomes: list) -> str | None:
    """Why this round is not a measurement of the genome, or None if it is.

    A halted researcher ('stopped') always loses the round. A provider error or crash loses
    it only if that researcher measured nothing, or if every researcher in the round was
    lost: one that already evaluated (and maybe submitted its best program) before a late
    failure is an ordinary result, so a flaky provider does not drop every sample."""
    hit = [o for o in outcomes if o.stop_reason in _NOT_MEASURED]
    everyone = bool(hit) and len(hit) == len(outcomes)
    for o in hit:
        if o.stop_reason == "stopped" or everyone or not _measured(o):
            why = _NOT_MEASURED[o.stop_reason]
            err = getattr(o, "error", None)
            return f"{why}: {truncate(str(err), 300)}" if err else why
    return None
