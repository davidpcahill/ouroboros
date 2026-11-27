from ouroboros import archive
from ouroboros.agents.research import (EditIn, Empty, FindingIn, Outcome, PackagesIn, PathIn, ResearchSession, RunIn,
                                       SkillIn, WriteIn)
from ouroboros.evolve import Evolver
from ouroboros.safety import Budget


def session(ctx, tmp_path, task="regression"):
    t = ctx.tasks[task]
    parent = archive.ensure_seed(ctx, t)
    rid = ctx.store.start_round(t.name, "g", "swarm:test", parent["holdout_score"])
    s = ResearchSession(ctx, task=t, genome=Evolver(ctx).active(), parent=parent, direction={"title": "kernels"},
                        round_id=rid, worker=0, run_dir=tmp_path / "w0", turns=10, budget=Budget())
    s._setup()
    return s


def test_workspace_has_brief_but_no_grader(ctx, tmp_path):
    s = session(ctx, tmp_path)
    names = {p.name for p in s.ws.iterdir()}
    assert {"solution.py", "TASK.md", "NOTES.md"} <= names
    assert "evaluate.py" not in names and "ouro_eval.py" not in names
    brief = s.brief([])
    for seed in ctx.grader.holdout_seeds(s.task):
        assert str(seed) not in brief


def test_paths_outside_the_workspace_are_denied(ctx, tmp_path):
    s = session(ctx, tmp_path)
    for out in (s.t_read(PathIn(path="../../data/ouroboros.db")), s.t_write(WriteIn(path="/tmp/x", content="x"))):
        assert out.denied and out.is_error
    assert s.t_read(PathIn(path="TASK.md")).content.startswith("# ")


def test_edit_requires_a_unique_match(ctx, tmp_path):
    s = session(ctx, tmp_path)
    s.t_write(WriteIn(path="a.py", content="x = 1\nx = 1\n"))
    assert s.t_edit(EditIn(path="a.py", old="x = 1", new="x = 2")).is_error
    assert not s.t_edit(EditIn(path="a.py", old="x = 1\nx = 1", new="x = 2")).is_error
    assert (s.ws / "a.py").read_text() == "x = 2\n"


def test_run_python_and_evaluate(ctx, tmp_path):
    s = session(ctx, tmp_path)
    r = s.t_run(RunIn(code="print(sum(range(10)))"))
    assert "45" in r.content and not r.is_error
    assert not list(s.ws.glob("_run_*.py"))  # scratch scripts are cleaned up
    e = s.t_evaluate(Empty())
    assert "score =" in e.content and s.parent_dev is not None and s.best_code is not None
    s.t_write(WriteIn(path="solution.py", content="import inspect\n" + s.task.seed_code))
    bad = s.t_evaluate(Empty())
    assert bad.denied and "integrity" in bad.content


def test_findings_and_skills_are_shared(ctx, tmp_path):
    s = session(ctx, tmp_path)
    s.t_finding(FindingIn(title="Ridge helps", insight="lambda 1e-2 best", evidence="dev 0.9"))
    assert ctx.store.search_findings("ridge lambda")
    assert s.t_skill(SkillIn(name="Bad Name", description="d", code="x")).is_error
    s.t_skill(SkillIn(name="rbf_kernel", description="RBF kernel matrix", code="def k(): pass"))
    s2 = session(ctx, tmp_path / "second")
    skills = s2._setup()
    assert any(r["name"] == "rbf_kernel" for r in skills) and (s2.ws / "skills" / "rbf_kernel.py").exists()


def test_tool_menu_follows_settings(ctx, tmp_path):
    s = session(ctx, tmp_path)
    names = {t.name for t in s.tools()}
    assert "install_packages" not in names  # local sandbox cannot build images
    assert "web_fetch" not in names  # web = "off" in the test config
    ctx.cfg.research.web = "server"  # the mock provider cannot run server tools, so host fetch is offered
    assert "web_fetch" in {t.name for t in s.tools()}
    assert s.t_packages(PackagesIn(packages=["numpy"], dockerfile="FROM x")).denied


def test_outcome_without_dev_improvement_skips_holdout(ctx, tmp_path):
    s = session(ctx, tmp_path)
    s.t_write(WriteIn(path="solution.py", content=s.task.seed_code.replace("lam = 1e-3", "lam = 1e3")))
    s.t_evaluate(Empty())
    o = Outcome(experiment_id=s.experiment_id, worker=0, task=s.task.name, direction={}, parent_id=s.parent["id"],
                parent_score=s.parent["holdout_score"])
    s._finalize(o)
    assert o.program_id is None and "does not beat" in (o.holdout_error or "")
    holdout_grades = [e for e in ctx.store.events_since(0) if e["kind"] == "grade" and e["data"].get("split") == "holdout"
                      and e["experiment_id"] == s.experiment_id]
    assert holdout_grades == []


def test_links_out_of_the_workspace_are_not_followed(ctx, tmp_path):
    s = session(ctx, tmp_path)
    (s.ws / "link").symlink_to(ctx.data_dir)
    assert "ouroboros.db" not in s.t_list(Empty()).content
    assert s.t_read(PathIn(path="link/ouroboros.db")).denied
