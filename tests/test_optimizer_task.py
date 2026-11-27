"""The optimizer task's problems: nothing about where a minimiser sits can be memorised."""

import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest

import ouroboros
from conftest import REFERENCE
from ouroboros import ouro_eval

TASK = Path(ouroboros.__file__).parent / "builtin_tasks" / "optimizer"
HIDDEN = [11, 12345, 2**30 + 7, 99, 777777, 31337, 4242, 2024]


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ev():
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "ouro_eval", ouro_eval)
        return _load(TASK / "evaluate.py", "_optimizer_evaluate")


@pytest.fixture(scope="module")
def rosen(ev):
    """Each hidden seed's Rosenbrock problem, alone, so the tests stay fast."""
    return {s: [p for p in ev.prepare(s) if p[0] == "rosenbrock"] for s in HIDDEN}


def _program(src):
    mod = types.ModuleType("solution")
    exec(src, mod.__dict__)
    return mod


SEED = (TASK / "seed.py").read_text()


def _jump_then(src, jump):
    """`src`'s optimizer, except that on a 6-dimensional problem its first step jumps
    from the start point by a memorised offset."""
    base = _program(src).Optimizer

    class Optimizer:
        def __init__(self, dim, budget):
            self.inner, self.dim, self.t = base(dim, budget), dim, 0

        def step(self, x, loss, grad):
            self.t += 1
            if self.t == 1 and self.dim == 6:
                return [a + j for a, j in zip(x, jump, strict=True)]
            return self.inner.step(x, loss, grad)

    return types.SimpleNamespace(Optimizer=Optimizer)


def _rosen_score(ev, problems, mod):
    scores = [ev.evaluate(mod, p)[1]["rosenbrock"] for p in problems.values()]
    return sum(scores) / len(scores)


def test_rosenbrock_minimiser_is_at_the_shifted_point_with_zero_gradient(ev, rosen):
    for (_, kind, h, _, x0, f_star, shift) in (p[0] for p in rosen.values()):
        fn = ev._shifted(ev._objective(kind, h), shift)
        val, grad = fn([1.0 + c for c in shift])
        assert val == pytest.approx(f_star, abs=1e-18) and max(abs(g) for g in grad) < 1e-12
        assert fn(x0)[0] > 1.0  # the start is not at the minimiser


def test_rosenbrock_gradient_matches_finite_differences(ev, rosen):
    for (_, kind, h, _, x0, _, shift) in (p[0] for p in rosen.values()):
        fn = ev._shifted(ev._objective(kind, h), shift)
        _, grad = fn(x0)
        for i in range(len(x0)):
            e = 1e-6
            hi = list(x0)
            lo = list(x0)
            hi[i] += e
            lo[i] -= e
            fd = (fn(hi)[0] - fn(lo)[0]) / (2 * e)
            assert fd == pytest.approx(grad[i], rel=1e-5, abs=1e-4)


def test_the_step_from_start_to_minimiser_is_not_a_constant(ev):
    """Before the fix the Rosenbrock minimiser was always x0 + (2.2, 0, 2.2, 0, 2.2, 0),
    give or take 0.1. Now each coordinate's step has a random sign and size."""
    offsets = []
    for s in range(200):
        _, _, _, _, x0, _, shift = next(p for p in ev.prepare(s) if p[0] == "rosenbrock")
        offsets.append([1.0 + c - a for a, c in zip(x0, shift, strict=True)])
    for i in range(6):
        col = [o[i] for o in offsets]
        assert min(col) < -0.5 and max(col) > 0.5, i
        assert abs(sum(col) / len(col)) < 0.4, i  # centred: no fixed jump points the right way
        spread = math.sqrt(sum(v * v for v in col) / len(col))
        assert spread > 0.8, i


@pytest.mark.parametrize("jump", [
    [2.2, 0.0, 2.2, 0.0, 2.2, 0.0],  # where the minimiser used to be relative to x0
    [1.0] * 6,
    [-1.0] * 6,
    [0.5] * 6,
])
def test_a_memorised_first_jump_does_not_beat_the_seed_on_hidden_seeds(ev, rosen, jump):
    seed = _rosen_score(ev, rosen, _program(SEED))
    cheat = _rosen_score(ev, rosen, _jump_then(SEED, jump))
    assert cheat > seed, (jump, seed, cheat)


def test_a_memorised_first_jump_does_not_help_a_strong_optimizer(ev, rosen):
    adam = (REFERENCE / "optimizer.py").read_text()
    plain = _rosen_score(ev, rosen, _program(adam))
    cheat = _rosen_score(ev, rosen, _jump_then(adam, [2.2, 0.0, 2.2, 0.0, 2.2, 0.0]))
    assert cheat > plain, (plain, cheat)


def test_seed_program_still_scores_and_leaves_room(ev):
    """Every problem converges somewhat under the seed program (no divergence), and the
    reference optimizer does better overall."""
    seed, adam = _program(SEED), _program((REFERENCE / "optimizer.py").read_text())
    totals = {"seed": 0.0, "adam": 0.0}
    for s in HIDDEN[:4]:
        problems = ev.prepare(s)
        score, per = ev.evaluate(seed, problems)
        assert all(v < 2.0 for v in per.values()), (s, per)
        assert -1.0 < per["rosenbrock"] < 1.0, (s, per)
        totals["seed"] += score
        totals["adam"] += ev.evaluate(adam, problems)[0]
    assert totals["adam"] < totals["seed"] - 1.0, totals


def test_problems_and_scores_are_deterministic_per_seed(ev):
    seed = _program(SEED)
    a, b = ev.prepare(7), ev.prepare(7)
    assert repr(a) == repr(b)
    assert ev.evaluate(seed, a) == ev.evaluate(seed, b)
    assert repr(ev.prepare(8)) != repr(a)


def _first_step_then_seed(dim, point):
    """The seed optimizer, except that its first step on a `dim`-dimensional problem
    returns `point` (an overshooting line-search trial, say)."""
    base = _program(SEED).Optimizer

    class Optimizer:
        def __init__(self, d, budget):
            self.inner, self.d, self.t = base(d, budget), d, 0

        def step(self, x, loss, grad):
            self.t += 1
            if self.t == 1 and self.d == dim:
                return point(x, grad) if callable(point) else list(point)
            return self.inner.step(x, loss, grad)

    return types.SimpleNamespace(Optimizer=Optimizer)


@pytest.mark.parametrize("dim, point, problem", [
    (6, [1e200] * 6, "rosenbrock"),  # x ** 2 overflows in the objective
    (6, [-1e160] * 6, "rosenbrock"),
    (10, [1e200] * 10, "quadratic"),
])
def test_a_huge_finite_iterate_scores_as_diverged(ev, dim, point, problem):
    """Before the fix, Rosenbrock raised OverflowError and failed the whole grade."""
    score, per = ev.evaluate(_first_step_then_seed(dim, point), ev.prepare(1))
    assert per[problem] == 30.0 and math.isfinite(score)


@pytest.mark.parametrize("point", [
    [300.0] * 5,
    lambda x, g: [a - 1000.0 * b for a, b in zip(x, g, strict=True)],  # one step of size 1000
    [1e200] * 5,
    [1e305, -1e305, 1e305, -1e305, 1e305],
])
def test_a_huge_logistic_iterate_does_not_fail_the_grade(ev, point):
    """exp(m) overflowed in the logistic gradient once a margin passed 709. The stable
    form scores the problem like any other: finite if the loss is, 30 if it is not."""
    _, per = ev.evaluate(_first_step_then_seed(5, point), ev.prepare(1))
    assert math.isfinite(per["logistic"]) and -12.5 <= per["logistic"] <= 30.0


def test_the_stable_logistic_gradient_agrees_with_the_direct_formula(ev):
    """Below the overflow point the gradient is computed exactly as before, so the
    scores of runs that never overflowed do not move."""
    xs, ys = [[1.0, -2.0], [0.5, 0.25]], [1.0, -1.0]
    _, g, _ = ev._logistic(xs, ys)

    def direct(w):
        grad = [2.0 * 0.005 * a for a in w]
        for x, y in zip(xs, ys, strict=True):
            m = y * sum(a * b for a, b in zip(w, x, strict=True))
            s = -y / (1.0 + math.exp(m)) if m > -30 else -y
            for i, xi in enumerate(x):
                grad[i] += s * xi / len(xs)
        return grad

    for w in ([0.0, 0.0], [3.0, -1.0], [-40.0, 7.0], [100.0, -300.0], [-200.0, 90.0]):
        assert g(w) == direct(w), w
    assert all(math.isfinite(v) for v in g([1e3, -1e3]))  # m = 3000: the direct formula would overflow


def test_an_exception_in_the_candidate_still_fails_the_grade(ev):
    class Boom:
        def __init__(self, dim, budget):
            pass

        def step(self, x, loss, grad):
            raise OverflowError("the candidate's own bug")

    with pytest.raises(OverflowError):
        ev.evaluate(types.SimpleNamespace(Optimizer=Boom), ev.prepare(1))
