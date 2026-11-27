import json
import random

from conftest import REFERENCE, use_provider
from ouroboros import archive
from ouroboros.evolve import Evolver
from ouroboros.llm.base import LLMResponse, ToolCall, Usage
from ouroboros.llm.mock import MockProvider
from ouroboros.swarm import run_round


class Hybrid:
    """Researchers write a known-better program; every other role is the mock."""

    name = "hybrid"
    model = "mock"

    def __init__(self, code: str, verdict: str = "accept") -> None:
        self.code, self.verdict, self.mock = code, verdict, MockProvider()

    def complete(self, *, system, messages, tools, effort=None, web=None):
        names = {t.name for t in tools}
        if "submit_review" in names:
            return LLMResponse("", [ToolCall("r", "submit_review", {"verdict": self.verdict, "issues": ["x"], "confidence": 0.9})],
                               "tool_use", Usage(), "mock")
        if "evaluate" not in names:
            return self.mock.complete(system=system, messages=messages, tools=tools, effort=effort, web=web)
        n = sum(1 for m in messages if m["role"] == "assistant")
        step = [ToolCall("a", "write_file", {"path": "solution.py", "content": self.code}),
                ToolCall("b", "evaluate", {}),
                ToolCall("c", "record_finding", {"title": "RBF kernel ridge", "insight": "kernels win", "evidence": "dev"}),
                ToolCall("d", "post_blackboard", {"text": "kernel ridge helps"}),
                ToolCall("e", "finish", {"summary": "Replaced OLS with RBF kernel ridge."})][min(n, 4)]
        return LLMResponse("", [step], "tool_use", Usage(), "mock")


def test_mock_swarm_round_runs_end_to_end(ctx):
    task = ctx.tasks["regression"]
    g = Evolver(ctx).active()
    r = run_round(ctx, task, g, rng=random.Random(0))
    assert r.status == "done" and len(r.outcomes) == 2
    row = ctx.store.one("SELECT * FROM rounds WHERE id=?", (r.round_id,))
    assert row["status"] == "done" and row["best_after"] is not None
    assert len(ctx.store.q("SELECT * FROM experiments WHERE round_id=?", (r.round_id,))) == 2
    assert ctx.store.board(r.round_id)  # lead posted the plan
    assert ctx.store.recent_findings("regression", kind="synthesis")
    assert (ctx.data_dir / "best" / "regression" / "solution.py").exists()
    info = json.loads((ctx.data_dir / "best" / "regression" / "score.json").read_text())
    assert info["seed_score"] is not None
    for o in r.outcomes:
        assert (ctx.data_dir / "runs" / f"round-{r.round_id:05d}" / f"worker-{o.worker}" / "trace.jsonl").exists()


def test_better_program_enters_archive(ctx):
    task = ctx.tasks["regression"]
    use_provider(ctx, Hybrid((REFERENCE / "regression.py").read_text()))
    g = Evolver(ctx).active()
    seed = archive.ensure_seed(ctx, task)
    r = run_round(ctx, task, g, workers=1, rng=random.Random(0))
    o = r.outcomes[0]
    assert o.stop_reason == "finished" and o.improved and o.review == "accept"
    assert task.better(r.best_after, seed["holdout_score"]) and r.improved
    best = archive.best(ctx, task)
    assert best["id"] == o.program_id and best["parent_id"] == seed["id"]
    assert ctx.store.recent_findings("regression", kind="result")
    assert ctx.store.search_findings("kernel ridge")
    lineage = archive.lineage(ctx, best["id"])
    assert [p["id"] for p in lineage] == [best["id"], seed["id"]]


def test_reviewer_rejection_keeps_program_out_of_archive(ctx):
    task = ctx.tasks["regression"]
    use_provider(ctx, Hybrid((REFERENCE / "regression.py").read_text(), verdict="reject"))
    r = run_round(ctx, task, Evolver(ctx).active(), workers=1, rng=random.Random(0))
    o = r.outcomes[0]
    assert o.program_id and o.review == "reject"
    assert ctx.store.program(o.program_id)["status"] == "rejected"
    assert archive.best(ctx, task)["status"] == "seed" and not r.improved


def test_single_mode_has_no_lead_or_synthesis(ctx):
    task = ctx.tasks["regression"]
    r = run_round(ctx, task, Evolver(ctx).active(), mode="single", rng=random.Random(1))
    assert len(r.outcomes) == 1 and r.synthesis is None
    assert not ctx.store.board(r.round_id)


class Broken(MockProvider):
    def complete(self, **kw):
        if "evaluate" in {t.name for t in kw["tools"]}:
            raise RuntimeError("researcher provider down")
        return super().complete(**kw)


def test_worker_failure_does_not_break_the_round(ctx):
    use_provider(ctx, Broken())
    r = run_round(ctx, ctx.tasks["regression"], Evolver(ctx).active(), rng=random.Random(2))
    assert r.status == "done" and all(o.stop_reason == "provider_error" for o in r.outcomes)


def test_parent_selection_prefers_best_but_explores(ctx):
    task = ctx.tasks["bandit"]
    seed = archive.ensure_seed(ctx, task)
    for i, s in enumerate([0.70, 0.75, 0.80]):
        ctx.store.add_program(id=f"p-{i}", task="bandit", parent_id=seed["id"], experiment_id=None, code="x", code_hash=str(i),
                              dev_score=s, holdout_score=s, metrics="{}", status="ok", direction="d")
    rng = random.Random(0)
    assert archive.select_parent(ctx, task, 0.0, rng)["id"] == "p-2"
    picks = {archive.select_parent(ctx, task, 1.0, rng)["id"] for _ in range(200)}
    assert len(picks) >= 3


def test_loop_stops_when_every_researcher_hits_provider_errors(cfg):
    from ouroboros.system import Ouroboros

    s = Ouroboros(cfg, provider="mock", sandbox="local", seed=0)
    try:
        use_provider(s.ctx, Broken())
        rep = s.loop(max_rounds=5)
        assert rep.rounds == 1 and "provider error" in rep.stopped_because
    finally:
        s.close()
