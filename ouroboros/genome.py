"""The genome: everything about the research team that the system may rewrite.

Mutable (the improver can change it): the lead, researcher, synthesizer and improver
prompts (the improver can rewrite its own prompt), the shared research strategy,
per-role effort, turns per researcher, swarm size, and exploration rate.

Not in the genome, so never self-modified: the grader, the reviewer, tools, the
sandbox, operating rules, budgets and caps.
"""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ouroboros.config import Config
from ouroboros.util import new_id, now_iso

MUTABLE_ROLES = ("lead", "researcher", "synthesizer", "improver")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
MAX_PROMPT_CHARS = 12000
MAX_STRATEGY_ITEMS = 40
MAX_STRATEGY_CHARS = 600

DEFAULT_PROMPTS = {
    "lead": (
        "You lead a small research team working on the task below. Decide what the team tries next.\n"
        "Read the state of the research: the best programs and their held-out scores, earlier findings, "
        "and open questions. Then propose research directions that differ from each other and from what "
        "has been tried. Each direction states a falsifiable hypothesis, why it could beat the current best, "
        "and a concrete first experiment. Mix refinement of the best approach with at least one "
        "structurally different family of methods. Researchers work in parallel and can see each other's "
        "notes on a shared blackboard."
    ),
    "researcher": (
        "You are a research engineer running experiments in a sandboxed workspace. Your goal is to improve "
        "the task score over the starting program in the task's program file, pursuing your assigned "
        "direction while using your own judgement.\n"
        "Work empirically: measure the starting score, form a hypothesis, change one thing, evaluate, keep "
        "what helps. Use run_python for scratch experiments and evaluate to grade the program on the "
        "development seeds. Final scores come from hidden held-out seeds, so prefer improvements that "
        "generalise over tuning to the dev seeds. The program must stay self-contained and well within the "
        "time limit. Record findings a future researcher would want (negative results too), save reusable "
        "code as skills, and post short progress notes to the team blackboard. Call finish when you have "
        "used your budget well or run out of promising ideas."
    ),
    "synthesizer": (
        "You are the team's scientific writer. Condense this round into what was learned: which hypotheses "
        "held up and which failed (with numbers), what the best approach is now and how it scores, and the "
        "most promising open questions for the next round. Be specific and quantitative; a future lead "
        "will plan from your summary."
    ),
    "improver": (
        "You improve the research team itself. You are given the team's genome (role prompts, research "
        "strategy, effort levels and budgets), its scores on a benchmark graded by an external grader, "
        "and traces of its recent work. Find the most likely cause of wasted effort or missed improvement "
        "and propose a targeted change to the genome that should raise the benchmark score. You may edit "
        "any role prompt in the genome, including this one. Keep changes focused enough that their effect "
        "can be measured, and say in the rationale what effect you expect. Earlier attempts and their "
        "results are listed; do not repeat changes that did not help."
    ),
}

DEFAULT_STRATEGY = [
    "Measure the starting score before changing anything.",
    "Change one thing at a time and re-evaluate; revert changes that hurt.",
    "Before tuning hyperparameters, try at least one structurally different method.",
    "Search prior findings and skills first; do not repeat experiments that already failed.",
    "Prototype ideas with run_python on small cases before editing the program file.",
    "Keep programs deterministic given the seed and comfortably inside the time limit.",
]


class Genome(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: new_id("g-"))
    parent_id: str | None = None
    generation: int = 0
    created_at: str = Field(default_factory=now_iso)
    prompts: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_PROMPTS))
    strategy: list[str] = Field(default_factory=lambda: list(DEFAULT_STRATEGY))
    effort: dict[str, str] = Field(
        default_factory=lambda: {"lead": "high", "researcher": "high", "synthesizer": "medium", "improver": "high"}
    )
    researcher_turns: int = 24
    workers: int = 3
    explore_rate: float = 0.3
    rationale: str = "initial genome"

    def prompt(self, role: str) -> str:
        return self.prompts.get(role) or DEFAULT_PROMPTS[role]

    def strategy_text(self) -> str:
        return "\n".join(f"- {s}" for s in self.strategy)

    def mutable_view(self) -> dict:
        return {
            "prompts": self.prompts,
            "strategy": self.strategy,
            "effort": self.effort,
            "researcher_turns": self.researcher_turns,
            "workers": self.workers,
            "explore_rate": self.explore_rate,
        }

    def to_json(self) -> str:
        return json.dumps(self.mutable_view(), indent=2)


class GenomeChanges(BaseModel):
    """What the improver may submit. Omitted fields are inherited from the parent."""

    model_config = ConfigDict(extra="forbid")

    prompts: dict[str, str] | None = None
    strategy: list[str] | None = None
    effort: dict[str, Literal["low", "medium", "high", "xhigh", "max"]] | None = None
    researcher_turns: int | None = None
    workers: int | None = None
    explore_rate: float | None = None


def initial(cfg: Config) -> Genome:
    """The starting genome, with budgets clamped to this config's caps."""
    g = Genome()
    g.researcher_turns = max(3, min(g.researcher_turns, cfg.research.max_turns))
    g.workers = max(1, min(g.workers, cfg.swarm.max_workers))
    return g


def validate(g: Genome, cfg: Config, parent: Genome | None = None) -> list[str]:
    """Check a genome against the caps. With ``parent``, numeric budgets are only
    checked when they changed (a config change can lower caps below inherited values;
    run_round clamps those at use time)."""
    errs: list[str] = []
    for role, text in g.prompts.items():
        if role not in MUTABLE_ROLES:
            errs.append(f"prompts: '{role}' is not a mutable role (allowed: {', '.join(MUTABLE_ROLES)})")
        if not text.strip():
            errs.append(f"prompts.{role} is empty")
        if len(text) > MAX_PROMPT_CHARS:
            errs.append(f"prompts.{role} is {len(text)} chars; max {MAX_PROMPT_CHARS}")
    if len(g.strategy) > MAX_STRATEGY_ITEMS:
        errs.append(f"strategy has {len(g.strategy)} items; max {MAX_STRATEGY_ITEMS}")
    errs += [f"strategy item {i} too long" for i, s in enumerate(g.strategy) if len(s) > MAX_STRATEGY_CHARS]
    for role, e in g.effort.items():
        if role not in MUTABLE_ROLES:
            errs.append(f"effort: '{role}' is not a mutable role")
        if e not in EFFORTS:
            errs.append(f"effort.{role}={e!r}; allowed {EFFORTS}")
    if (parent is None or g.researcher_turns != parent.researcher_turns) and not 3 <= g.researcher_turns <= cfg.research.max_turns:
        errs.append(f"researcher_turns must be in [3, {cfg.research.max_turns}]")
    if (parent is None or g.workers != parent.workers) and not 1 <= g.workers <= cfg.swarm.max_workers:
        errs.append(f"workers must be in [1, {cfg.swarm.max_workers}]")
    if not 0.0 <= g.explore_rate <= 1.0:
        errs.append("explore_rate must be in [0, 1]")
    return errs


def apply_changes(parent: Genome, changes: GenomeChanges, rationale: str) -> Genome:
    data = parent.model_dump()
    upd = changes.model_dump(exclude_none=True)
    if "prompts" in upd:
        data["prompts"] = {**parent.prompts, **upd.pop("prompts")}
    if "effort" in upd:
        data["effort"] = {**parent.effort, **upd.pop("effort")}
    data.update(upd)
    data.update(
        id=new_id("g-"), parent_id=parent.id, generation=parent.generation + 1, created_at=now_iso(), rationale=rationale
    )
    return Genome.model_validate(data)


def diff(a: Genome, b: Genome) -> list[str]:
    """Human-readable list of what changed from a to b."""
    out = []
    va, vb = a.mutable_view(), b.mutable_view()
    for k in va:
        if va[k] == vb[k]:
            continue
        if k == "prompts":
            for role in sorted(set(va[k]) | set(vb[k])):
                if va[k].get(role) != vb[k].get(role):
                    out.append(f"prompts.{role}: rewritten ({len(va[k].get(role, ''))} -> {len(vb[k].get(role, ''))} chars)")
        elif k == "strategy":
            added = [s for s in vb[k] if s not in va[k]]
            removed = [s for s in va[k] if s not in vb[k]]
            out += [f"strategy +: {s}" for s in added] + [f"strategy -: {s}" for s in removed]
            if not added and not removed:  # same items as a set: the order or the duplicates changed
                out.append("strategy: items reordered" if sorted(va[k]) == sorted(vb[k]) else "strategy: duplicate items changed")
        else:
            out.append(f"{k}: {va[k]} -> {vb[k]}")
    return out
