"""Every built-in task must give a real signal: the grader ranks a known better
program above the seed."""

import pytest

from conftest import REFERENCE
from ouroboros.tasks import discover_tasks

TASKS = ["bandit", "regression", "optimizer", "sequence"]


def test_builtin_tasks_are_discovered():
    tasks = discover_tasks()
    assert set(TASKS) <= set(tasks)
    for t in tasks.values():
        assert t.seed_code and t.evaluator.exists()
        assert "evaluate.py" not in t.brief()


@pytest.mark.parametrize("name", TASKS)
def test_reference_beats_seed(ctx, name):
    t = ctx.tasks[name]
    seed = ctx.grader.grade(t, t.seed_code, "dev")
    ref = ctx.grader.grade(t, (REFERENCE / f"{name}.py").read_text(), "dev")
    assert seed.ok, seed.feedback()
    assert ref.ok, ref.feedback()
    assert t.better(ref.score, seed.score), (name, seed.score, ref.score)


def test_gain_is_direction_aware(ctx):
    mx, mn = ctx.tasks["bandit"], ctx.tasks["regression"]
    assert mx.gain(0.5, 0.6) > 0 and mx.gain(0.6, 0.5) < 0
    assert mn.gain(1.0, 0.5) > 0 and mn.gain(0.5, 1.0) < 0
    assert -1.0 <= mn.gain(1.0, 1e9) and mn.gain(1.0, -1e9) <= 2.0


def test_custom_task_dirs_override_builtins(tmp_path):
    d = tmp_path / "regression"
    d.mkdir()
    (d / "task.toml").write_text('name = "regression"\ntitle = "custom"\ndescription = "x"\ndirection = "minimize"\n')
    (d / "seed.py").write_text("x = 1\n")
    (d / "evaluate.py").write_text("")
    assert discover_tasks([tmp_path])["regression"].title == "custom"
