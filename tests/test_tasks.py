"""Every built-in task must give a real signal: the grader ranks a known better
program above the seed."""

import os

import pytest

from conftest import REFERENCE
from ouroboros.tasks import discover_tasks, load_task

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


def test_optimizer_optima_cannot_be_hardcoded(ctx):
    """A program that jumps to where the minimisers used to be must not beat the seed on hidden seeds."""
    t = ctx.tasks["optimizer"]
    hardcoded = (
        "class Optimizer:\n"
        "    def __init__(self, dim, budget):\n"
        "        self.dim = dim\n"
        "    def step(self, x, loss, grad):\n"
        "        if self.dim == 10:\n"
        "            return [0.0] * 10\n"
        "        if self.dim == 6:\n"
        "            return [1.0] * 6\n"
        "        return [a - 0.5 * g for a, g in zip(x, grad)]\n"
    )
    seed = ctx.grader.grade(t, t.seed_code, "holdout")
    hard = ctx.grader.grade(t, hardcoded, "holdout")
    assert seed.ok and hard.ok, (seed.feedback(), hard.feedback())
    assert hard.score > -1.0 and t.better(seed.score, hard.score), (seed.score, hard.score)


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


def test_support_files_include_subdirectories_but_no_links_out(tmp_path):
    d = tmp_path / "my_task"
    (d / "data" / "sub").mkdir(parents=True)
    (d / "task.toml").write_text('name = "my_task"\ntitle = "t"\ndescription = "x"\ndirection = "minimize"\n')
    for name in ("seed.py", "evaluate.py", "README.md", "helper.py", "data/train.csv", "data/sub/more.txt", "data/README.md"):
        (d / name).write_text(name)
    for junk in ("__pycache__/helper.cpython-313.pyc", ".git/config", "data/.cache"):
        (d / junk).parent.mkdir(parents=True, exist_ok=True)
        (d / junk).write_text("junk")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    (d / "link_out.txt").symlink_to(outside / "secret.txt")
    (d / "linked_dir").symlink_to(outside)
    (d / "data" / "link_in.csv").symlink_to(d / "data" / "train.csv")

    t = load_task(d)
    rel = sorted(str(p.relative_to(d.resolve())) for p in t.support_files())
    assert rel == ["data/README.md", "data/link_in.csv", "data/sub/more.txt", "data/train.csv", "helper.py"]

    dest = tmp_path / "grade"
    dest.mkdir()
    t.copy_support_files(dest)
    assert (dest / "data" / "sub" / "more.txt").read_text() == "data/sub/more.txt"
    assert (dest / "data" / "link_in.csv").read_text() == "data/train.csv" and not (dest / "data" / "link_in.csv").is_symlink()
    assert not (dest / "link_out.txt").exists() and not (dest / "linked_dir").exists()
    assert not (dest / "__pycache__").exists() and not (dest / "evaluate.py").exists()


def test_solution_files_pick_which_support_files_stay_for_the_solution(tmp_path):
    d = tmp_path / "kept"
    (d / "data" / "public").mkdir(parents=True)
    (d / "task.toml").write_text('name = "kept"\ntitle = "t"\ndescription = "x"\ndirection = "minimize"\n'
                                 'solution_files = ["./data/public/", "vocab.txt"]\n')
    for name in ("seed.py", "evaluate.py", "vocab.txt", "helper.py", "data/test.json", "data/public/a.txt"):
        (d / name).write_text(name)
    t = load_task(d)
    assert t.solution_files == ["data/public", "vocab.txt"]
    assert sorted(t.hidden_support_files()) == ["data/test.json", "helper.py"]
    assert "`data/public`" in t.brief() and "`vocab.txt`" in t.brief()
    assert "Files your program can read" not in discover_tasks()["regression"].brief()


@pytest.mark.parametrize("bad", ["../secret.txt", "/etc/passwd", ".", "data/../../x"])
def test_solution_files_must_stay_inside_the_task(tmp_path, bad):
    d = tmp_path / "bad"
    d.mkdir()
    (d / "task.toml").write_text('name = "bad"\ntitle = "t"\ndescription = "x"\ndirection = "minimize"\n'
                                 f'solution_files = ["{bad}"]\n')
    (d / "seed.py").write_text("")
    (d / "evaluate.py").write_text("")
    with pytest.raises(ValueError, match="solution_files"):
        load_task(d)


def test_keep_evaluator_is_an_option_and_off_by_default(tmp_path):
    d = tmp_path / "mp_task"
    d.mkdir()
    (d / "task.toml").write_text('name = "mp_task"\ntitle = "t"\ndescription = "x"\ndirection = "minimize"\n'
                                 "keep_evaluator = true\n")
    (d / "seed.py").write_text("")
    (d / "evaluate.py").write_text("")
    assert load_task(d).keep_evaluator is True
    assert discover_tasks()["regression"].keep_evaluator is False


@pytest.mark.skipif(not hasattr(os, "chflags"), reason="needs chflags (macOS, BSD)")
def test_support_files_are_copied_without_their_file_flags(tmp_path):
    """Finder's Locked checkbox sets uchg: the grading copy must stay deletable."""
    import stat

    d = tmp_path / "locked_task"
    (d / "data").mkdir(parents=True)
    (d / "task.toml").write_text('name = "locked_task"\ntitle = "t"\ndescription = "x"\ndirection = "minimize"\n')
    for name in ("seed.py", "evaluate.py", "data/test.json"):
        (d / name).write_text(name)
    (d / "data" / "test.json").chmod(0o444)
    os.chflags(d / "data" / "test.json", stat.UF_IMMUTABLE)
    try:
        dest = tmp_path / "grade"
        dest.mkdir()
        load_task(d).copy_support_files(dest)
        copy = dest / "data" / "test.json"
        assert copy.read_text() == "data/test.json" and stat.S_IMODE(copy.stat().st_mode) == 0o444
        assert not copy.stat().st_flags & stat.UF_IMMUTABLE
        copy.unlink()
    finally:
        os.chflags(d / "data" / "test.json", 0)
