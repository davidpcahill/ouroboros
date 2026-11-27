"""Regression evaluator. Targets for the test set are drawn before the solution is imported."""

import math
import random

from ouro_eval import run

D, N_TRAIN, N_TEST, NOISE = 4, 160, 400, 0.1
_sin, _tanh, _exp, _isfinite = math.sin, math.tanh, math.exp, math.isfinite


def prepare(seed):
    rng = random.Random(seed)
    a = [rng.uniform(0.5, 1.5) for _ in range(5)]
    w = rng.uniform(1.0, 2.5)
    ph = rng.uniform(0.0, math.pi)
    c = [rng.uniform(-1.0, 1.0) for _ in range(D)]

    def f(x):
        bump = _exp(-sum((xi - ci) ** 2 for xi, ci in zip(x, c)))
        return (
            a[0] * _sin(w * x[0] + ph)
            + a[1] * 0.5 * x[1] ** 2
            - a[2] * 0.8 * x[2] * x[3]
            + a[3] * 0.6 * _tanh(2.0 * x[3])
            + a[4] * 1.5 * bump
        )

    def sample(n):
        xs = [[rng.uniform(-2.0, 2.0) for _ in range(D)] for _ in range(n)]
        ys = [f(x) + rng.gauss(0.0, NOISE) for x in xs]
        return xs, ys

    x_tr, y_tr = sample(N_TRAIN)
    x_te, y_te = sample(N_TEST)
    return x_tr, y_tr, x_te, y_te


def evaluate(mod, data):
    x_tr, y_tr, x_te, y_te = data
    predict = mod.fit([r[:] for r in x_tr], list(y_tr))
    preds = list(predict([r[:] for r in x_te]))
    if len(preds) != len(y_te):
        raise ValueError(f"predict returned {len(preds)} values for {len(y_te)} inputs")
    preds = [float(p) for p in preds]
    if not all(_isfinite(p) for p in preds):
        raise ValueError("predict returned non-finite values")
    mse = sum((p - t) ** 2 for p, t in zip(preds, y_te)) / len(y_te)
    mean = sum(y_te) / len(y_te)
    var = sum((t - mean) ** 2 for t in y_te) / len(y_te)
    return mse / var, {"mse": mse, "target_var": var}


if __name__ == "__main__":
    run(prepare, evaluate)
