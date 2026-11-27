import json
import random

import pytest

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


class StoppedMidSession(Hybrid):
    """A reviewer that would reject; a human stop arrives after the researcher evaluated."""

    def __init__(self, ctx, code, how):
        super().__init__(code, verdict="reject")
        self.ctx, self.how, self.reviews = ctx, how, 0

    def complete(self, *, system, messages, tools, effort=None, web=None):
        names = {t.name for t in tools}
        if "submit_review" in names:
            self.reviews += 1
        if "evaluate" in names and sum(1 for m in messages if m["role"] == "assistant") == 2:
            eid = self.ctx.store.one("SELECT id FROM experiments ORDER BY id DESC LIMIT 1")["id"]
            if self.how == "halt":
                self.ctx.kill.halt(eid, "looks suspicious")
            else:
                self.ctx.kill.set("stop everything")
        return super().complete(system=system, messages=messages, tools=tools, effort=effort, web=web)


def test_stopped_or_halted_experiment_program_is_held_for_a_human(ctx):
    from ouroboros.swarm import held_programs, resolve_held

    task = ctx.tasks["regression"]
    for how in ("halt", "stop"):
        prov = StoppedMidSession(ctx, (REFERENCE / "regression.py").read_text(), how)
        use_provider(ctx, prov)
        r = run_round(ctx, task, Evolver(ctx).active(), workers=1, mode="single", rng=random.Random(0))
        o = r.outcomes[0]
        assert o.stop_reason == "stopped" and o.program_id and o.improved
        assert o.review == "held" and prov.reviews == 0 and not r.accepted and not r.improved
        assert ctx.store.program(o.program_id)["status"] == "held"
        assert archive.best(ctx, task)["status"] == "seed"
        assert json.loads((ctx.data_dir / "best" / "regression" / "score.json").read_text())["program"] != o.program_id
        rv = json.loads(ctx.store.one("SELECT review FROM experiments WHERE id=?", (o.experiment_id,))["review"])
        assert rv["verdict"] == "held" and "review skipped" in rv["issues"][0]
        ctx.kill.clear()
    held = [row["id"] for row in held_programs(ctx)]
    assert len(held) == 2
    resolve_held(ctx, held[0], approve=False)
    resolve_held(ctx, held[1], approve=True)
    assert ctx.store.program(held[0])["status"] == "rejected"
    assert archive.best(ctx, task)["id"] == held[1]
    assert json.loads((ctx.data_dir / "best" / "regression" / "score.json").read_text())["program"] == held[1]
    assert not held_programs(ctx)


def test_reviewer_stopped_before_a_verdict_does_not_accept(ctx, tmp_path):
    from ouroboros.agents import roles
    from ouroboros.safety import Budget
    from ouroboros.util import Trace

    use_provider(ctx, Hybrid("x = 1\n", verdict="accept"))
    ctx.kill.set("stop")
    rv = roles.review(ctx, ctx.tasks["regression"], parent_code="x = 0\n", code="x = 1\n", parent_score=1.0, dev=0.5,
                      holdout=0.5, summary="", violations=[], round_id=1, experiment_id=1, budget=Budget(),
                      trace=Trace(tmp_path / "r.jsonl", ctx.redact))
    assert rv.verdict == "held" and rv.error and "kill switch" in rv.error


class FatalInReview(Hybrid):
    """Researchers write a better program; the reviewer's own call hits a fatal provider error."""

    def __init__(self, code):
        super().__init__(code, verdict="reject")
        self.reviews = 0

    def complete(self, *, system, messages, tools, effort=None, web=None):
        if "submit_review" in {t.name for t in tools}:
            from ouroboros.llm.base import FatalProviderError

            self.reviews += 1
            raise FatalProviderError("Claude plan usage limit reached: You've hit your limit")
        return super().complete(system=system, messages=messages, tools=tools, effort=effort, web=web)


def test_fatal_provider_error_in_review_holds_the_program(ctx):
    task = ctx.tasks["regression"]
    prov = FatalInReview((REFERENCE / "regression.py").read_text())
    use_provider(ctx, prov)
    r = run_round(ctx, task, Evolver(ctx).active(), workers=1, mode="single", rng=random.Random(0))
    o = r.outcomes[0]
    assert o.stop_reason == "finished" and o.improved and prov.reviews == 1
    assert ctx.kill.is_set() and ctx.kill.reason().startswith("provider error: ")
    assert o.review == "held" and not r.accepted and not r.improved
    assert ctx.store.program(o.program_id)["status"] == "held"
    assert archive.best(ctx, task)["status"] == "seed"
    rv = json.loads(ctx.store.one("SELECT review FROM experiments WHERE id=?", (o.experiment_id,))["review"])
    assert rv["verdict"] == "held" and "plan usage limit" in rv["error"]


def test_reviewer_budget_stop_holds_the_program(ctx, tmp_path):
    # A spent budget (the global daily or total cap) means the reviewer never ran: hold the
    # program for a human instead of accepting it unreviewed.
    from ouroboros.agents import roles
    from ouroboros.safety import Budget
    from ouroboros.util import Trace

    use_provider(ctx, Hybrid("x = 1\n", verdict="reject"))
    spent = Budget(1.0)
    spent.charge(2.0)
    rv = roles.review(ctx, ctx.tasks["regression"], parent_code="x = 0\n", code="x = 1\n", parent_score=1.0, dev=0.5,
                      holdout=0.5, summary="", violations=[], round_id=1, experiment_id=1, budget=spent,
                      trace=Trace(tmp_path / "r.jsonl", ctx.redact))
    assert rv.verdict == "held" and "limit" in rv.issues[0] and rv.error


class ReviewerFails(Hybrid):
    """The reviewer's call fails in an ordinary way: a non-fatal provider error, or no tool call."""

    def __init__(self, code, how):
        super().__init__(code, verdict="reject")
        self.how = how

    def complete(self, *, system, messages, tools, effort=None, web=None):
        if "submit_review" in {t.name for t in tools}:
            if self.how == "provider_error":
                from ouroboros.llm.base import ProviderError

                raise ProviderError("API error 500: overloaded")
            return LLMResponse("no verdict", [], "end_turn", Usage(), "mock")
        return super().complete(system=system, messages=messages, tools=tools, effort=effort, web=web)


@pytest.mark.parametrize("how,stop_reason", [("provider_error", "provider_error"), ("words", "no_tool_calls")])
def test_reviewer_failing_without_a_stop_still_accepts(ctx, tmp_path, how, stop_reason):
    from ouroboros.agents import roles
    from ouroboros.safety import Budget
    from ouroboros.util import Trace

    use_provider(ctx, ReviewerFails("x = 1\n", how))
    rv = roles.review(ctx, ctx.tasks["regression"], parent_code="x = 0\n", code="x = 1\n", parent_score=1.0, dev=0.5,
                      holdout=0.5, summary="", violations=[], round_id=1, experiment_id=1, budget=Budget(),
                      trace=Trace(tmp_path / "r.jsonl", ctx.redact))
    assert rv.verdict == "accept" and stop_reason in rv.issues[0] and not ctx.kill.is_set()


class GlobalCapInRound(Hybrid):
    """Each researcher call costs $1 against a $3.50 daily cap; the reviewer would reject."""

    def __init__(self, code):
        super().__init__(code, verdict="reject")
        self.reviews = 0

    def complete(self, *, system, messages, tools, effort=None, web=None):
        names = {t.name for t in tools}
        if "submit_review" in names:
            self.reviews += 1
        r = super().complete(system=system, messages=messages, tools=tools, effort=effort, web=web)
        if "evaluate" in names:
            r.cost_usd = 1.0
        return r


def test_reaching_the_daily_cap_mid_round_holds_the_program(ctx):
    # The researcher stops on the global cap after its program was graded; the reviewer's
    # first budget check then fails too. The program must wait for a human, not be accepted.
    ctx.budget.daily, ctx.budget.total = 3.5, 0.0
    ctx.cfg.research.max_usd_per_experiment = 0
    task = ctx.tasks["regression"]
    prov = GlobalCapInRound((REFERENCE / "regression.py").read_text())
    use_provider(ctx, prov)
    r = run_round(ctx, task, Evolver(ctx).active(), workers=1, mode="single", rng=random.Random(0))
    o = r.outcomes[0]
    assert o.stop_reason == "budget" and o.program_id and prov.reviews == 0
    assert o.review == "held" and not r.accepted
    assert ctx.store.program(o.program_id)["status"] == "held"
    assert archive.best(ctx, task)["id"] != o.program_id


class TouchStop(Hybrid):
    """A human runs `touch <data_dir>/STOP` (an empty file) while the researcher works."""

    def __init__(self, ctx, code):
        super().__init__(code)
        self.ctx = ctx

    def complete(self, *, system, messages, tools, effort=None, web=None):
        if "evaluate" in {t.name for t in tools} and sum(1 for m in messages if m["role"] == "assistant") == 2:
            (self.ctx.data_dir / "STOP").touch()
        return super().complete(system=system, messages=messages, tools=tools, effort=effort, web=web)


def test_empty_stop_file_holds_the_program_with_the_reviewer_off(ctx):
    ctx.cfg.swarm.reviewer = False
    task = ctx.tasks["regression"]
    use_provider(ctx, TouchStop(ctx, (REFERENCE / "regression.py").read_text()))
    r = run_round(ctx, task, Evolver(ctx).active(), workers=1, mode="single", rng=random.Random(0))
    o = r.outcomes[0]
    assert ctx.kill.is_set() and ctx.kill.reason() == ""
    assert o.stop_reason == "stopped" and o.program_id and o.review == "held" and not r.accepted
    assert ctx.store.program(o.program_id)["status"] == "held"
    assert archive.best(ctx, task)["status"] == "seed"
    rv = json.loads(ctx.store.one("SELECT review FROM experiments WHERE id=?", (o.experiment_id,))["review"])
    assert "kill switch set" in rv["issues"][0]
