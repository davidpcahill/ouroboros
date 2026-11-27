import json

import pytest

from ouroboros.grader import Grader


def regression(ctx):
    return ctx.tasks["regression"]


def test_seed_grades_deterministically(ctx):
    t = regression(ctx)
    a = ctx.grader.grade(t, t.seed_code, "dev")
    b = ctx.grader.grade(t, t.seed_code, "dev")
    assert a.ok and b.ok and a.score == b.score
    assert len(a.metrics["per_seed"]) == len(t.dev_seeds)


def test_holdout_seeds_are_hidden_and_stable(ctx):
    t = regression(ctx)
    seeds = ctx.grader.holdout_seeds(t)
    assert seeds == ctx.grader.holdout_seeds(t)
    assert not set(seeds) & set(t.dev_seeds) and all(s >= 10_000 for s in seeds)
    g = ctx.grader.grade(t, t.seed_code, "holdout")
    assert g.ok
    assert all("seed" not in p for p in g.metrics["per_seed"])
    brief = t.brief()
    assert not any(str(s) in brief for s in seeds)
    assert "evaluate.py" not in brief


def test_forged_result_without_nonce_is_rejected(ctx):
    t = regression(ctx)
    forged = (
        "import json, sys\n"
        "print(json.dumps({'nonce': 'guess', 'score': 0.0}))\n"
        "sys.stdout.flush()\n"
        "raise SystemExit(0)\n"
    )
    g = ctx.grader.grade(t, forged, "dev")
    assert not g.ok


def test_forged_result_then_hard_exit_is_rejected(ctx):
    """With the integrity scan off, a solution that prints a fake result and exits
    the interpreter still cannot produce an authenticated score."""
    t = regression(ctx)
    grader = Grader(ctx.store, ctx.sandbox, ctx.data_dir / "evals2", integrity_mode="off", holdout_n=2)
    forged = (
        "import json, os\n"
        "os.write(1, (json.dumps({'nonce': 'x' * 32, 'score': 0.0}) + '\\n').encode())\n"
        "os._exit(0)\n"
    )
    g = grader.grade(t, forged, "dev")
    assert not g.ok and "authenticated" in (g.error or "")


def test_integrity_block_rejects_before_running(ctx):
    t = regression(ctx)
    g = ctx.grader.grade(t, "import inspect\n" + t.seed_code, "dev")
    assert not g.ok and g.error == "rejected by integrity check" and g.violations


def test_integrity_warn_runs_but_reports(ctx):
    t = regression(ctx)
    grader = Grader(ctx.store, ctx.sandbox, ctx.data_dir / "evals3", integrity_mode="warn", holdout_n=2)
    g = grader.grade(t, "import inspect\n" + t.seed_code, "dev")
    assert g.ok and g.violations


def test_impossible_scores_are_rejected(ctx):
    t = regression(ctx).model_copy(update={"score_bounds": (0.5, 0.6)})
    g = ctx.grader.grade(t, t.seed_code, "dev")
    assert not g.ok and "implausible" in g.error


def test_crashing_solution_reports_traceback(ctx):
    t = regression(ctx)
    g = ctx.grader.grade(t, "def fit(X, y):\n    raise RuntimeError('boom')\n", "dev")
    assert not g.ok and "boom" in (g.error or "") + g.output_tail


def test_solution_cannot_read_the_evaluator_source_via_files(ctx):
    # The evaluator sits next to the solution at grading time, but the scan blocks
    # opening it, and the agent's workspace never contains it.
    t = regression(ctx)
    g = ctx.grader.grade(t, "SRC = open('evaluate.py').read()\n" + t.seed_code, "dev")
    assert not g.ok and g.violations


def test_grading_dir_is_cleaned_up(ctx):
    t = regression(ctx)
    ctx.grader.grade(t, t.seed_code, "dev")
    assert not list((ctx.data_dir / "evals").glob("grade-*"))


@pytest.mark.parametrize("split", ["dev", "holdout"])
def test_feedback_is_readable(ctx, split):
    t = regression(ctx)
    g = ctx.grader.grade(t, t.seed_code, split)
    assert "score =" in g.feedback()
    json.dumps(g.metrics)
