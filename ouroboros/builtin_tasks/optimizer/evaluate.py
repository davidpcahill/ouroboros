"""Optimizer evaluator. Problems, noise and reference optima are built before the solution is imported."""

import math
import random

from ouro_eval import run

BUDGET = 150
DIVERGED = 1e30
SHIFT = 3.0
ROSEN_START = 1.5  # Rosenbrock starts in [-1.5, 1.5]^6 before mirroring and shifting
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
            if m <= -30:
                s = -y
            elif m < 709.0:  # exp(m) is finite
                s = -y / (1.0 + _exp(m))
            else:  # 1 / (1 + e^m) is e^-m to double precision, without overflowing
                s = -y * _exp(-m)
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

    # Rosenbrock's start gets its own offset from the minimiser at (1, ..., 1), and
    # below each coordinate is mirrored about the minimiser at random. (Six uniform
    # draws take as many values from `rng` as the six Gaussian ones they replace, so
    # the other problems are the same per seed as before.)
    x0 = [rng.uniform(-ROSEN_START, ROSEN_START) for _ in range(6)]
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

    # Translate every problem, start point included, by a per-seed offset, so the
    # minimisers sit somewhere new on every seed and cannot be memorised. Drawn last,
    # so everything above is the same per seed as before the offsets existed.
    out = []
    for name, kind, h, noise, x0, f_star in problems:
        shift = [rng.uniform(-SHIFT, SHIFT) for _ in x0]
        out.append((name, kind, h, noise, [a + b for a, b in zip(x0, shift, strict=True)], f_star, shift))

    # Translating moves the start and the minimiser together, so for Rosenbrock the
    # step from x0 to the minimiser would still be the same on every seed. Mirroring
    # each coordinate about the minimiser at random makes that step point a different
    # way on every seed, so no fixed jump from x0 helps on average (the quadratics and
    # the logistic problem already draw their start independently of the minimiser).
    # A mirror is a sign flip per coordinate: gradient descent, Adam and other
    # per-coordinate methods follow the same path as on the unmirrored function.
    i = next(i for i, p in enumerate(out) if p[0] == "rosenbrock")
    name, _, h, noise, x0, f_star, shift = out[i]
    signs = [1.0 if rng.random() < 0.5 else -1.0 for _ in x0]
    x0 = [1.0 + c + s * (a - 1.0 - c) for a, s, c in zip(x0, signs, shift, strict=True)]
    out[i] = (name, ("rosen", signs), h, noise, x0, f_star, shift)
    return out


def _objective(kind, h):
    if kind == "quad":
        def f(x):
            hx = [sum(r[j] * x[j] for j in range(len(x))) for r in h]
            return 0.5 * sum(a * b for a, b in zip(x, hx)), hx
        return f
    if kind[0] == "rosen":
        signs = kind[1]

        def f(z):
            x = [1.0 + s * (v - 1.0) for s, v in zip(signs, z, strict=True)]  # mirror about the minimiser
            val = 0.0
            grad = [0.0] * len(x)
            for i in range(len(x) - 1):
                a = x[i + 1] - x[i] ** 2  # not x * x: libm's pow rounds differently, and scores must not move
                b = 1.0 - x[i]
                val += 100.0 * a * a + b * b
                grad[i] += -400.0 * x[i] * a - 2.0 * b
                grad[i + 1] += 200.0 * a
            return val, [s * g for s, g in zip(signs, grad, strict=True)]
        return f
    _, xs, ys = kind
    lf, lg, _ = _logistic(xs, ys)
    return lambda x: (lf(x), lg(x))


def _shifted(fn, shift):
    return lambda x: fn([a - b for a, b in zip(x, shift, strict=True)])


def evaluate(mod, problems):
    per = {}
    for name, kind, h, noise, x0, f_star, shift in problems:
        fn = _shifted(_objective(kind, h), shift)
        dim = len(x0)
        opt = mod.Optimizer(dim, BUDGET)
        x = list(x0)
        diverged = False
        for t in range(BUDGET):
            try:
                loss, grad = fn(x)
            except (OverflowError, ZeroDivisionError):  # a huge but finite iterate
                diverged = True
                break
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
            try:
                final, _ = fn(x)
                diverged = not _isfinite(final) or abs(final) > DIVERGED
            except (OverflowError, ZeroDivisionError):
                diverged = True
        per[name] = 30.0 if diverged else _log10(max(final - f_star, 0.0) + 1e-12)
    return sum(per.values()) / len(per), per


if __name__ == "__main__":
    run(prepare, evaluate)
