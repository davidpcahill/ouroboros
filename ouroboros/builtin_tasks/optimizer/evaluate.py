"""Optimizer evaluator. Problems, noise and reference optima are built before the solution is imported."""

import math
import random

from ouro_eval import run

BUDGET = 150
DIVERGED = 1e30
_log10, _exp, _log, _isfinite, _sqrt = math.log10, math.exp, math.log, math.isfinite, math.sqrt


def _rotation(rng, n):
    vecs = []
    while len(vecs) < n:
        v = [rng.gauss(0.0, 1.0) for _ in range(n)]
        for u in vecs:
            d = sum(a * b for a, b in zip(v, u))
            v = [a - d * b for a, b in zip(v, u)]
        norm = _sqrt(sum(a * a for a in v))
        if norm > 1e-8:
            vecs.append([a / norm for a in v])
    return vecs


def _quadratic(rng, n, cond, rotate):
    lam = [cond ** (i / (n - 1)) for i in range(n)]
    if rotate:
        q = _rotation(rng, n)
        h = [[sum(q[k][i] * lam[k] * q[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
    else:
        h = [[lam[i] if i == j else 0.0 for j in range(n)] for i in range(n)]
    return h


def _logistic_data(rng):
    n, d = 200, 5
    w_true = [rng.gauss(0.0, 1.5) for _ in range(d)]
    xs = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(n)]
    ys = []
    for x in xs:
        z = sum(a * b for a, b in zip(w_true, x))
        p = 1.0 / (1.0 + _exp(-z))
        ys.append(1.0 if rng.random() < p else -1.0)
    return xs, ys


def _logistic(xs, ys, reg=0.005):
    n = len(xs)

    def f(w):
        total = 0.0
        for x, y in zip(xs, ys):
            m = y * sum(a * b for a, b in zip(w, x))
            total += _log(1.0 + _exp(-m)) if m > -30 else -m
        return total / n + reg * sum(a * a for a in w)

    def g(w):
        grad = [2.0 * reg * a for a in w]
        for x, y in zip(xs, ys):
            m = y * sum(a * b for a, b in zip(w, x))
            s = -y / (1.0 + _exp(m)) if m > -30 else -y
            for i, xi in enumerate(x):
                grad[i] += s * xi / n
        return grad

    def hess(w):
        d = len(w)
        h = [[(2.0 * reg if i == j else 0.0) for j in range(d)] for i in range(d)]
        for x in xs:
            m = sum(a * b for a, b in zip(w, x))
            p = 1.0 / (1.0 + _exp(-m))
            c = p * (1 - p) / n
            for i in range(d):
                for j in range(d):
                    h[i][j] += c * x[i] * x[j]
        return h

    return f, g, hess


def _solve(a, b):
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            fct = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= fct * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


def prepare(seed):
    rng = random.Random(seed)
    problems = []

    h1 = _quadratic(rng, 10, 1000.0, rotate=True)
    problems.append(("quadratic", "quad", h1, None, [rng.gauss(0.0, 1.0) for _ in range(10)], 0.0))

    x0 = [-1.2 if i % 2 == 0 else 1.0 for i in range(6)]
    x0 = [a + rng.gauss(0.0, 0.1) for a in x0]
    problems.append(("rosenbrock", "rosen", None, None, x0, 0.0))

    h3 = _quadratic(rng, 10, 100.0, rotate=False)
    noise = [[rng.gauss(0.0, 0.5) for _ in range(10)] for _ in range(BUDGET)]
    problems.append(("noisy_quadratic", "quad", h3, noise, [rng.gauss(0.0, 1.0) for _ in range(10)], 0.0))

    xs, ys = _logistic_data(rng)
    f, g, hess = _logistic(xs, ys)
    w = [0.0] * 5
    for _ in range(40):  # Newton's method gives the reference optimum
        step = _solve(hess(w), g(w))
        w = [a - b for a, b in zip(w, step)]
    problems.append(("logistic", ("logistic", xs, ys), None, None, [rng.gauss(0.0, 0.5) for _ in range(5)], f(w)))
    return problems


def _objective(kind, h):
    if kind == "quad":
        def f(x):
            hx = [sum(r[j] * x[j] for j in range(len(x))) for r in h]
            return 0.5 * sum(a * b for a, b in zip(x, hx)), hx
        return f
    if kind == "rosen":
        def f(x):
            val = 0.0
            grad = [0.0] * len(x)
            for i in range(len(x) - 1):
                a = x[i + 1] - x[i] ** 2
                b = 1.0 - x[i]
                val += 100.0 * a * a + b * b
                grad[i] += -400.0 * x[i] * a - 2.0 * b
                grad[i + 1] += 200.0 * a
            return val, grad
        return f
    _, xs, ys = kind
    lf, lg, _ = _logistic(xs, ys)
    return lambda x: (lf(x), lg(x))


def evaluate(mod, problems):
    per = {}
    for name, kind, h, noise, x0, f_star in problems:
        fn = _objective(kind, h)
        dim = len(x0)
        opt = mod.Optimizer(dim, BUDGET)
        x = list(x0)
        diverged = False
        for t in range(BUDGET):
            loss, grad = fn(x)
            if not _isfinite(loss) or abs(loss) > DIVERGED:
                diverged = True
                break
            if noise is not None:
                grad = [a + b for a, b in zip(grad, noise[t])]
            nxt = opt.step(list(x), float(loss), list(grad))
            nxt = [float(v) for v in nxt]
            if len(nxt) != dim:
                raise ValueError(f"step returned {len(nxt)} values for a {dim}-dimensional problem")
            if not all(_isfinite(v) for v in nxt):
                diverged = True
                break
            x = nxt
        if not diverged:
            final, _ = fn(x)
            diverged = not _isfinite(final) or abs(final) > DIVERGED
        per[name] = 30.0 if diverged else _log10(max(final - f_star, 0.0) + 1e-12)
    return sum(per.values()) / len(per), per


if __name__ == "__main__":
    run(prepare, evaluate)
