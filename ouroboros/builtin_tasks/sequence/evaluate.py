"""Sequence-prediction evaluator. Streams are generated before the solution is imported."""

import math
import random

from ouro_eval import run

A, LENGTH, MIX = 8, 2500, 0.001
_log2, _isfinite = math.log2, math.isfinite


def _dirichlet(rng, alpha, k):
    g = [rng.gammavariate(alpha, 1.0) + 1e-12 for _ in range(k)]
    s = sum(g)
    return [v / s for v in g]


def _draw(rng, p):
    u, acc = rng.random(), 0.0
    for i, pi in enumerate(p):
        acc += pi
        if u < acc:
            return i
    return len(p) - 1


def _markov2(rng):
    table = {(a, b): _dirichlet(rng, 0.3, A) for a in range(A) for b in range(A)}
    seq = [rng.randrange(A), rng.randrange(A)]
    while len(seq) < LENGTH:
        seq.append(_draw(rng, table[(seq[-2], seq[-1])]))
    return seq


def _periodic(rng):
    period = rng.randint(7, 13)
    pattern = [rng.randrange(A) for _ in range(period)]
    return [pattern[t % period] if rng.random() > 0.1 else rng.randrange(A) for t in range(LENGTH)]


def _switching(rng):
    chains = [[_dirichlet(rng, 0.2, A) for _ in range(A)] for _ in range(2)]
    seq, which, left = [rng.randrange(A)], 0, rng.randint(300, 700)
    while len(seq) < LENGTH:
        if left == 0:
            which, left = 1 - which, rng.randint(300, 700)
        seq.append(_draw(rng, chains[which][seq[-1]]))
        left -= 1
    return seq


def prepare(seed):
    rng = random.Random(seed)
    return [("markov2", _markov2(rng)), ("periodic", _periodic(rng)), ("switching", _switching(rng))]


def evaluate(mod, streams):
    per = {}
    for name, seq in streams:
        model = mod.Model(A)
        bits = 0.0
        for s in seq:
            p = [float(v) for v in model.predict()]
            if len(p) != A or not all(_isfinite(v) and v >= 0.0 for v in p) or sum(p) <= 0.0:
                raise ValueError("predict() must return 8 finite, non-negative numbers with a positive sum")
            total = sum(p)
            q = (1.0 - MIX) * p[s] / total + MIX / A
            bits -= _log2(q)
            model.update(s)
        per[name] = bits / len(seq)
    return sum(per.values()) / len(per), per


if __name__ == "__main__":
    run(prepare, evaluate)
