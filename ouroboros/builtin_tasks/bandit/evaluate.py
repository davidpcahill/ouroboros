"""Bandit evaluator. All randomness is drawn in prepare(), before the policy is imported."""

import random

from ouro_eval import run

ENVS = [("bernoulli", 10, 2000), ("bernoulli-close", 10, 2000), ("gaussian", 10, 2000), ("bernoulli-sparse", 50, 3000)]


def prepare(seed):
    rng = random.Random(seed)
    envs = []
    for kind, k, horizon in ENVS:
        if kind == "bernoulli":
            mu = [rng.random() for _ in range(k)]
        elif kind == "bernoulli-close":
            best = 0.4 + 0.2 * rng.random()
            mu = [best - 0.03 - 0.12 * rng.random() for _ in range(k)]
            mu[rng.randrange(k)] = best
        elif kind == "gaussian":
            mu = [rng.gauss(0.0, 1.0) for _ in range(k)]
        else:
            mu = [0.02 + 0.04 * rng.random() for _ in range(k)]
            mu[rng.randrange(k)] = 0.12
        if kind == "gaussian":
            noise = [rng.gauss(0.0, 1.0) for _ in range(horizon)]
        else:
            noise = [rng.random() for _ in range(horizon)]
        envs.append({"kind": kind, "k": k, "T": horizon, "mu": mu, "noise": noise, "policy_seed": rng.randrange(2**31)})
    return envs


def evaluate(mod, envs):
    per_env = {}
    for env in envs:
        k, horizon, mu, noise = env["k"], env["T"], env["mu"], env["noise"]
        gaussian = env["kind"] == "gaussian"
        random.seed(env["policy_seed"])
        policy = mod.Policy(k, horizon)
        pseudo = 0.0
        for t in range(horizon):
            a = policy.select()
            try:
                a = a.__index__()
            except AttributeError:
                raise ValueError(f"select() returned non-integer {a!r}") from None
            if not 0 <= a < k:
                raise ValueError(f"select() returned out-of-range arm {a}")
            m = mu[a]
            pseudo += m
            reward = m + noise[t] if gaussian else (1.0 if noise[t] < m else 0.0)
            policy.update(a, reward)
        best = max(mu) * horizon
        avg = sum(mu) / k * horizon
        per_env[env["kind"]] = (pseudo - avg) / (best - avg)
    return sum(per_env.values()) / len(per_env), per_env


if __name__ == "__main__":
    run(prepare, evaluate)
