import pytest

from conftest import Scripted, call, use_provider
from ouroboros.evolve import Evolver
from ouroboros.genome import MUTABLE_ROLES, Genome, GenomeChanges, apply_changes, diff, validate


def fixed_fitness(ev: Evolver, gains: dict[str, float]):
    """Replace benchmarking with fixed gains: the first genome gets gains['parent'],
    every later one gains['child']."""

    def evaluate(g):
        key = "parent" if not ev.ctx.store.genome_evals(g.id) and g.parent_id is None else "child"
        ev.ctx.store.add_genome_eval(g.id, "regression", gains[key], None, None, None)
        return gains[key]

    ev.evaluate = evaluate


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
    with pytest.raises(Exception):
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
    assert gain >= 0.0
    rows = ctx.store.genome_evals(g.id)
    assert len(rows) == 1 and rows[0]["baseline"] is not None
    x = ctx.store.one("SELECT * FROM experiments WHERE genome_id=?", (g.id,))
    seed = ctx.store.seed_program("regression")
    assert x["parent_program_id"] == seed["id"]
