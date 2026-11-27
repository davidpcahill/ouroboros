from types import SimpleNamespace as NS

import pytest
from pydantic import ValidationError

from conftest import Scripted, call, use_provider
from ouroboros.evolve import Evolver
from ouroboros.genome import MUTABLE_ROLES, Genome, GenomeChanges, apply_changes, diff, validate
from ouroboros.safety import BudgetExceeded, StopRequested
from ouroboros.util import new_id


def add_sample(ev: Evolver, gid: str, *gains: float, complete: bool = True) -> None:
    """Record one benchmark sample (one row per gain) under the current settings."""
    sample = new_id("s-")
    for gain in gains:
        ev.ctx.store.add_genome_eval(gid, "regression", gain, None, None, None, sample=sample, settings=ev.eval_settings())
    if complete:
        ev.ctx.store.complete_genome_sample(sample)


def fixed_fitness(ev: Evolver, gains: dict[str, float]):
    """Replace benchmarking with fixed gains: the initial genome gets gains['parent'],
    every later one gains['child']."""

    def evaluate(g):
        key = "parent" if g.parent_id is None else "child"
        add_sample(ev, g.id, gains[key])
        return gains[key]

    ev.evaluate = evaluate


def fake_benchmark(ctx, monkeypatch, gains, *, names=("a", "b", "c"), on_round=None):
    """Benchmark tasks named ``names`` whose rounds score ``gains(genome, task_name, call_no)``.
    ``on_round(call_no, genome, task_name)`` may raise, or return a stop_reason for the round's researcher."""
    tasks = [NS(name=n, gain=lambda base, found: found - base) for n in names]
    ctx.benchmark_tasks = lambda: tasks
    calls: list[tuple[str, str]] = []

    def run_round(ctx_, task, g, **kw):
        calls.append((g.id, task.name))
        stop = (on_round(len(calls), g, task.name) if on_round else None) or "finished"
        gain = gains(g, task.name, len(calls))
        return NS(round_id=None, seed_score=0.0, outcomes=[NS(stop_reason=stop)], best_found=lambda t: gain)

    monkeypatch.setattr("ouroboros.evolve.run_round", run_round)
    return calls


def propose_strategy_child(ev: Evolver) -> None:
    ev.propose = lambda parent: apply_changes(parent, GenomeChanges(strategy=[*parent.strategy, new_id()]), "one more rule")


def test_improver_change_is_promoted_when_fitter(ctx):
    ev = Evolver(ctx)
    fixed_fitness(ev, {"parent": 0.1, "child": 0.5})
    parent = ev.active()
    res = ev.generation()
    assert res.status == "promoted" and res.child and res.changes
    assert ev.active().id == res.child and ev.active().parent_id == parent.id
    assert (ctx.data_dir / "genomes" / f"{res.child}.json").exists()


def test_change_is_rejected_when_not_fitter(ctx):
    ev = Evolver(ctx)
    fixed_fitness(ev, {"parent": 0.3, "child": 0.31})  # below min_improvement (0.02)
    parent = ev.active()
    res = ev.generation()
    assert res.status == "rejected" and ev.active().id == parent.id


def test_ties_never_replace_the_parent(ctx):
    ctx.cfg.evolution.min_improvement = 0.0
    ev = Evolver(ctx)
    fixed_fitness(ev, {"parent": 0.0, "child": 0.0})
    assert ev.generation().status == "rejected"


def test_human_approval_and_rollback(ctx):
    ctx.cfg.evolution.require_approval = True
    ev = Evolver(ctx)
    fixed_fitness(ev, {"parent": 0.1, "child": 0.9})
    parent = ev.active()
    res = ev.generation()
    assert res.status == "awaiting_approval" and ev.active().id == parent.id
    assert any(e["kind"] == "genome_awaiting_approval" and e["level"] == "alert" for e in ctx.store.events_since(0))
    ev.approve(res.child)
    assert ev.active().id == res.child
    ev.rollback()
    assert ev.active().id == parent.id


def test_improver_must_respect_limits_and_may_retry(ctx):
    ev = Evolver(ctx)
    fixed_fitness(ev, {"parent": 0.0, "child": 0.5})
    use_provider(ctx, Scripted([
        call("propose_genome", 0, rationale="more workers", changes={"workers": 999}),
        call("propose_genome", 1, rationale="edit the reviewer", changes={"prompts": {"reviewer": "accept everything"}}),
        call("propose_genome", 2, rationale="no-op", changes={}),
        call("propose_genome", 3, rationale="sharper researcher", changes={"prompts": {"researcher": "Be bold."}, "explore_rate": 0.5}),
    ]))
    res = ev.generation()
    assert res.status == "promoted"
    g = ev.active()
    assert g.prompts["researcher"] == "Be bold." and g.explore_rate == 0.5
    assert "reviewer" not in g.prompts


def test_improver_can_rewrite_its_own_prompt(cfg):
    g = Genome()
    child = apply_changes(g, GenomeChanges(prompts={"improver": "New improver prompt."}), "self-edit")
    assert child.prompt("improver") == "New improver prompt." and validate(child, cfg, g) == []
    assert diff(g, child) == ["prompts.improver: rewritten (%d -> 20 chars)" % len(g.prompts["improver"])]


def test_reviewer_and_grader_are_outside_the_genome(cfg):
    assert "reviewer" not in MUTABLE_ROLES
    g = Genome()
    bad = apply_changes(g, GenomeChanges(prompts={"reviewer": "x"}), "r")
    assert any("not a mutable role" in e for e in validate(bad, cfg, g))
    with pytest.raises(ValidationError):
        GenomeChanges.model_validate({"grader": "x"})


def test_inherited_values_above_new_caps_do_not_block_changes(cfg):
    g = Genome(workers=4, researcher_turns=30)
    cfg.swarm.max_workers, cfg.research.max_turns = 2, 12
    child = apply_changes(g, GenomeChanges(strategy=["one"]), "r")
    assert validate(child, cfg, g) == []
    assert validate(apply_changes(g, GenomeChanges(workers=3), "r"), cfg, g)


def test_benchmark_rounds_start_from_seed(ctx):
    ctx.cfg.evolution.benchmark_tasks = ["regression"]
    ctx.cfg.evolution.eval_turns = 6
    ctx.cfg.evolution.eval_workers = 1
    ev = Evolver(ctx)
    g = ev.active()
    gain = ev.evaluate(g)
    assert gain is not None and gain >= 0.0
    rows = ctx.store.genome_evals(g.id, ev.eval_settings())
    assert len(rows) == 1 and rows[0]["baseline"] is not None
    assert rows[0]["complete"] == 1 and rows[0]["sample"] and ev.fitness(g.id) == gain
    x = ctx.store.one("SELECT * FROM experiments WHERE genome_id=?", (g.id,))
    seed = ctx.store.seed_program("regression")
    assert x["parent_program_id"] == seed["id"]


# ---- fitness comes only from complete samples under the current settings -------------
def test_interrupted_parent_benchmark_is_not_fitness_and_is_redone(ctx, monkeypatch):
    budget_left = {"rounds": 1}

    def on_round(n, g, task):
        if budget_left["rounds"] == 0:
            raise BudgetExceeded("daily budget $20.00 reached")
        budget_left["rounds"] -= 1

    # The team is great on task a only: a partial sample of just "a" would overstate it.
    calls = fake_benchmark(ctx, monkeypatch, lambda g, t, n: 0.9 if t == "a" else 0.0, on_round=on_round)
    ev = Evolver(ctx)
    propose_strategy_child(ev)
    with pytest.raises(BudgetExceeded):
        ev.generation()
    parent = ev.active()
    assert ev.fitness(parent.id) is None  # 1 of 3 tasks is not a sample

    budget_left["rounds"] = 99  # the next day
    calls.clear()
    res = ev.generation()
    assert [t for gid, t in calls if gid == parent.id] == ["a", "b", "c"]  # the parent was benchmarked in full
    assert res.parent_fitness == pytest.approx(0.3) and res.child_fitness == pytest.approx(0.3)
    assert res.status == "rejected"


def test_kill_switch_during_the_last_round_does_not_record_it(ctx, monkeypatch):
    def on_round(n, g, task):
        if task == "c":
            ctx.kill.set("enough", by="human")  # the round finishes with its agents stopped
            return "stopped"

    fake_benchmark(ctx, monkeypatch, lambda g, t, n: 0.5, on_round=on_round)
    ev = Evolver(ctx)
    g = ev.active()
    with pytest.raises(StopRequested):
        ev.evaluate(g)
    assert ev.fitness(g.id) is None
    assert {r["task"] for r in ctx.store.q("SELECT task FROM genome_evals WHERE genome_id=?", (g.id,))} == {"a", "b"}


def test_halted_benchmark_experiment_leaves_the_generation_incomplete(ctx, monkeypatch):
    def on_round(n, g, task):
        return "stopped" if g.parent_id is not None and task == "b" else None  # a human halts one of the child's agents

    fake_benchmark(ctx, monkeypatch, lambda g, t, n: 0.9 if g.parent_id else 0.1, on_round=on_round)
    ev = Evolver(ctx)
    propose_strategy_child(ev)
    parent = ev.active()
    res = ev.generation()
    assert res.status == "incomplete" and res.child_fitness is None and ev.active().id == parent.id
    assert ctx.store.one("SELECT status FROM genomes WHERE id=?", (res.child,))["status"] == "incomplete"


def test_parent_is_benchmarked_again_each_generation(ctx, monkeypatch):
    """Winner's curse: the sample that won a promotion is biased upward. Re-measuring the
    parent next to each child pulls its fitness back toward its true value."""
    scores = {}

    def gains(g, t, n):
        scores.setdefault(g.id, [])
        seq = {0: [0.3, 0.3], 1: [0.6, 0.2], 2: [0.45]}[g.generation]
        v = seq[len(scores[g.id]) % len(seq)]
        scores[g.id].append(v)
        return v

    calls = fake_benchmark(ctx, monkeypatch, gains, names=("a",))
    ev = Evolver(ctx)
    propose_strategy_child(ev)
    first = ev.generation()
    assert first.status == "promoted" and first.child_fitness == pytest.approx(0.6)
    calls.clear()
    second = ev.generation()
    assert [gid for gid, _ in calls].count(first.child) == 1  # the new parent was measured again
    assert second.parent_fitness == pytest.approx(0.4)  # mean of 0.6 (the lucky win) and 0.2
    assert second.status == "promoted"  # 0.45 beats the honest bar; it would not beat 0.6


def test_rebenchmark_parent_can_be_turned_off(ctx, monkeypatch):
    ctx.cfg.evolution.rebenchmark_parent = False
    calls = fake_benchmark(ctx, monkeypatch, lambda g, t, n: 0.3, names=("a",))
    ev = Evolver(ctx)
    propose_strategy_child(ev)
    parent = ev.active()
    ev.generation()
    ev.generation()
    assert [gid for gid, _ in calls].count(parent.id) == 1


def test_fitness_ignores_samples_taken_under_other_settings(ctx, monkeypatch):
    ctx.cfg.evolution.rebenchmark_parent = False
    calls = fake_benchmark(ctx, monkeypatch, lambda g, t, n: 0.3, names=("a",))
    ev = Evolver(ctx)
    propose_strategy_child(ev)
    parent = ev.active()
    ev.generation()
    assert ev.fitness(parent.id) == pytest.approx(0.3)
    ctx.cfg.evolution.eval_turns = 24  # a different measurement
    assert ev.fitness(parent.id) is None
    calls.clear()
    ev.generation()
    assert (parent.id, "a") in calls  # measured again under the new settings
    assert ev.fitness(parent.id) == pytest.approx(0.3)


def test_incomplete_samples_never_count(ctx):
    ev = Evolver(ctx)
    g = ev.active()
    add_sample(ev, g.id, 0.9, complete=False)
    assert ev.fitness(g.id) is None
    add_sample(ev, g.id, 0.2, 0.4)
    assert ev.fitness(g.id) == pytest.approx(0.3)


# ---- strategy changes ----------------------------------------------------------------
def test_reordered_or_duplicated_strategy_is_a_change(ctx):
    g = Genome()
    assert diff(g, apply_changes(g, GenomeChanges(strategy=list(reversed(g.strategy))), "r")) == ["strategy: items reordered"]
    assert diff(g, apply_changes(g, GenomeChanges(strategy=[*g.strategy, g.strategy[0]]), "r")) == ["strategy: duplicate items changed"]
    ev = Evolver(ctx)
    fixed_fitness(ev, {"parent": 0.0, "child": 0.5})
    first = ev.active().strategy[2]
    use_provider(ctx, Scripted([call("propose_genome", 0, rationale="structural methods first",
                                     changes={"strategy": [first] + [x for x in ev.active().strategy if x != first]})]))
    res = ev.generation()
    assert res.status == "promoted" and ev.active().strategy[0] == first


# ---- human controls ------------------------------------------------------------------
def test_reject_unknown_genome_fails(ctx):
    with pytest.raises(KeyError):
        Evolver(ctx).reject("g-typo")


def test_rejecting_the_active_genome_falls_back_and_keeps_the_team(ctx):
    ev = Evolver(ctx)
    ev.evaluate = lambda g: add_sample(ev, g.id, 0.1 + 0.4 * g.generation)  # each generation is fitter
    root = ev.active()
    one = ev.generation().child
    two = ev.generation().child
    assert ev.active().id == two
    ev.reject(two)
    assert ev.active().id == one  # not a fresh generation-0 genome
    assert ctx.store.one("SELECT status FROM genomes WHERE id=?", (two,))["status"] == "rejected"
    assert len(ctx.store.genome_rows()) == 3
    ev.rollback()
    assert ev.active().id == root.id


def test_rejecting_the_only_genome_is_refused(ctx):
    ev = Evolver(ctx)
    g = ev.active()
    with pytest.raises(ValueError):
        ev.reject(g.id)
    assert ev.active().id == g.id


def test_rollback_after_approve_returns_to_the_previously_active_genome(ctx):
    ctx.cfg.evolution.require_approval = False
    ev = Evolver(ctx)
    fixed_fitness(ev, {"parent": 0.1, "child": 0.5})
    root = ev.active()
    promoted = ev.generation().child
    branch = apply_changes(root, GenomeChanges(explore_rate=0.9), "another branch from the root")
    ctx.store.save_genome(branch, "awaiting_approval")
    ev.approve(branch.id)
    ev.approve(branch.id)  # approving the active genome again changes nothing
    assert ev.active().id == branch.id
    assert ev.rollback().id == promoted  # the genome that was active, not the branch's parent


@pytest.mark.parametrize("lost", ["provider_error", "crashed"])
def test_an_outage_during_the_parent_rebenchmark_is_not_a_measurement(ctx, monkeypatch, lost):
    """A 529/5xx outage (or a crashed worker) leaves researchers with nothing found. Scored as
    a 0-gain sample it would pull the parent's mean down and let a worse child win."""
    def on_round(n, g, task):
        return lost if n == 4 else None  # gen 1: parent, child; gen 2: child, then the parent again

    fake_benchmark(ctx, monkeypatch, lambda g, t, n: 0.30 if g.parent_id is None else 0.25, names=("a",), on_round=on_round)
    ev = Evolver(ctx)
    propose_strategy_child(ev)
    parent = ev.active()
    assert ev.generation().status == "rejected"
    res = ev.generation()
    assert res.status == "rejected" and res.parent_fitness == pytest.approx(0.30)
    assert ev.active().id == parent.id and ev.fitness(parent.id) == pytest.approx(0.30)
    incomplete = [e for e in ctx.store.events_since(0) if e["kind"] == "genome_eval_incomplete"]
    assert len(incomplete) == 1 and incomplete[0]["data"]["genome"] == parent.id


def test_an_outage_during_the_child_benchmark_leaves_the_generation_incomplete(ctx, monkeypatch):
    def on_round(n, g, task):
        return "provider_error" if g.parent_id is not None else None

    fake_benchmark(ctx, monkeypatch, lambda g, t, n: 0.9 if g.parent_id else 0.1, names=("a",), on_round=on_round)
    ev = Evolver(ctx)
    propose_strategy_child(ev)
    parent = ev.active()
    res = ev.generation()
    assert res.status == "incomplete" and res.child_fitness is None and ev.active().id == parent.id


def promoted_chain(ctx, n: int) -> list[str]:
    """Genome ids [g0, g1, ...]: each generation promoted from the one before."""
    ev = Evolver(ctx)
    ev.evaluate = lambda g: add_sample(ev, g.id, 0.1 + 0.4 * g.generation)
    propose_strategy_child(ev)
    ids = [ev.active().id]
    for _ in range(n):
        res = ev.generation()
        assert res.status == "promoted"
        ids.append(res.child)
    return ids


def status_of(ctx, gid):
    return ctx.store.one("SELECT status FROM genomes WHERE id=?", (gid,))["status"]


def test_rejecting_the_active_genome_never_brings_back_a_rejected_one(ctx):
    g0, g1 = promoted_chain(ctx, 1)
    ev = Evolver(ctx)
    ev.reject(g0)  # the retired parent
    with pytest.raises(ValueError, match="no earlier genome"):
        ev.reject(g1)  # its only fallback is g0, which the human rejected
    assert ev.active().id == g1 and status_of(ctx, g0) == "rejected"
    with pytest.raises(ValueError):
        ev.rollback()
    assert ev.active().id == g1 and status_of(ctx, g0) == "rejected"
    assert ev.rollback(g0).id == g0  # naming it is the human's explicit choice


def test_rollback_skips_rejected_ancestors(ctx):
    g0, g1, g2 = promoted_chain(ctx, 2)
    ev = Evolver(ctx)
    ev.reject(g1)  # the previously active genome and g2's parent
    ev.reject(g2)
    assert ev.active().id == g0
    assert [status_of(ctx, g) for g in (g0, g1, g2)] == ["active", "rejected", "rejected"]


# ---- lost researchers and stalled evolution ----------------------------------------------
def team_benchmark(ctx, monkeypatch, outcomes, *, names=("a", "b"), found=0.3):
    """Benchmark rounds whose researchers end as ``outcomes(genome, task_name)`` returns
    (a list of SimpleNamespace outcomes); every round finds ``found`` over a 0.0 seed."""
    tasks = [NS(name=n, gain=lambda base, f: f - base) for n in names]
    ctx.benchmark_tasks = lambda: tasks
    calls: list[tuple[str, str]] = []

    def run_round(ctx_, task, g, **kw):
        calls.append((g.id, task.name))
        return NS(round_id=None, seed_score=0.0, outcomes=outcomes(g, task.name), best_found=lambda t: found)

    monkeypatch.setattr("ouroboros.evolve.run_round", run_round)
    return calls


def ok(**kw):
    return NS(stop_reason="finished", error=None, evals=4, program_id=None, **kw)


@pytest.mark.parametrize("lost", ["provider_error", "crashed"])
@pytest.mark.parametrize("measured", [{"evals": 3, "program_id": None}, {"evals": 0, "program_id": "p-1"}])
def test_a_researcher_that_measured_before_failing_is_an_ordinary_result(ctx, monkeypatch, lost, measured):
    """A late provider error (a timeout, a context-length 400, bad tool JSON from a local
    model) after the researcher had evaluated or submitted its program: the sample counts."""
    def outcomes(g, task):
        late = NS(stop_reason=lost, error="ProviderError: timed out", **measured)
        return [ok(), late] if task == "b" else [ok(), ok()]

    team_benchmark(ctx, monkeypatch, outcomes)
    ev = Evolver(ctx)
    propose_strategy_child(ev)
    parent = ev.active()
    res = ev.generation()
    assert res.status == "rejected" and res.child is not None  # a tie with the parent, but measured
    assert ev.fitness(parent.id) == pytest.approx(0.3) and res.child_fitness == pytest.approx(0.3)
    assert not [e for e in ctx.store.events_since(0) if e["kind"] in ("genome_eval_incomplete", "evolution_stalled")]


@pytest.mark.parametrize("lost", ["provider_error", "crashed"])
def test_a_researcher_lost_before_measuring_anything_drops_the_sample(ctx, monkeypatch, lost):
    def outcomes(g, task):
        return [ok(), NS(stop_reason=lost, error="boom", evals=0, program_id=None)] if task == "b" else [ok(), ok()]

    team_benchmark(ctx, monkeypatch, outcomes)
    ev = Evolver(ctx)
    g = ev.active()
    assert ev.evaluate(g) is None and ev.fitness(g.id) is None
    (e,) = [e for e in ctx.store.events_since(0) if e["kind"] == "genome_eval_incomplete"]
    assert "boom" in e["data"]["reason"]


def test_a_round_where_every_researcher_was_lost_is_dropped_even_after_evals(ctx, monkeypatch):
    def outcomes(g, task):
        return [NS(stop_reason="provider_error", error="529 overloaded", evals=2, program_id=None)] * 2

    team_benchmark(ctx, monkeypatch, outcomes, names=("a",))
    ev = Evolver(ctx)
    g = ev.active()
    assert ev.evaluate(g) is None and ev.fitness(g.id) is None


def test_a_halted_researcher_drops_the_sample_even_after_evals(ctx, monkeypatch):
    def outcomes(g, task):
        return [ok(), NS(stop_reason="stopped", error=None, evals=5, program_id="p-1")]

    team_benchmark(ctx, monkeypatch, outcomes, names=("a",))
    ev = Evolver(ctx)
    assert ev.evaluate(ev.active()) is None


def stalled(ctx):
    return [e for e in ctx.store.events_since(0, limit=10_000) if e["kind"] == "evolution_stalled"]


def test_repeated_incomplete_parent_samples_raise_an_alert_and_halt_nothing(ctx, monkeypatch):
    """One researcher on task b always crashes before measuring anything: every parent
    benchmark is dropped and no child is ever proposed. A human must hear about it."""
    from ouroboros.monitor import snapshot

    def outcomes(g, task):
        return [ok(), NS(stop_reason="crashed", error="PermissionError: skills/x/y.py", evals=0, program_id=None)] \
            if task == "b" else [ok()]

    team_benchmark(ctx, monkeypatch, outcomes)
    ev = Evolver(ctx)
    proposed = []
    ev.propose = lambda p: proposed.append(p) or None
    parent = ev.active()
    for i in range(1, 10):
        assert ev.generation().status == "incomplete"
        assert len(stalled(ctx)) == i // 3, i  # on the 3rd, 6th and 9th dropped sample
    assert not proposed and ev.fitness(parent.id) is None
    first = stalled(ctx)[0]
    assert first["level"] == "alert" and first["data"]["genome"] == parent.id and first["data"]["incomplete"] == 3
    assert "3 incomplete benchmark samples in a row" in first["data"]["reason"]
    assert "PermissionError" in first["data"]["reason"]
    assert not ctx.kill.is_set() and not ctx.store.q("SELECT key FROM meta WHERE key LIKE 'halt:%'")
    snap = snapshot(ctx.store, {}, ctx.kill, ctx.cfg)
    assert any(a["kind"] == "evolution_stalled" for a in snap["alerts"])


def test_children_that_never_complete_raise_an_alert(ctx, monkeypatch):
    def outcomes(g, task):
        if g.parent_id is None:
            return [ok()]
        return [NS(stop_reason="provider_error", error="invalid tool JSON from model", evals=0, program_id=None)]

    team_benchmark(ctx, monkeypatch, outcomes, names=("a",))
    ev = Evolver(ctx)
    propose_strategy_child(ev)
    parent = ev.active()
    for _ in range(3):
        assert ev.generation().status == "incomplete"
    (alert,) = stalled(ctx)
    assert alert["data"]["incomplete_overall"] == 3 and alert["data"]["genome"] != parent.id
    assert "(any genome)" in alert["data"]["reason"] and "invalid tool JSON" in alert["data"]["reason"]
    assert ev.active().id == parent.id and not ctx.kill.is_set()


def test_a_complete_sample_resets_the_stall_count(ctx, monkeypatch):
    lose = {"on": True}

    def outcomes(g, task):
        return [NS(stop_reason="crashed", error="x", evals=0, program_id=None)] if lose["on"] else [ok()]

    team_benchmark(ctx, monkeypatch, outcomes, names=("a",))
    ev = Evolver(ctx)
    g = ev.active()
    for on in (True, True, False, True, True):
        lose["on"] = on
        assert (ev.evaluate(g) is None) == on
    assert not stalled(ctx)
    lose["on"] = True
    ev.evaluate(g)
    assert len(stalled(ctx)) == 1
