"""Baseline: epsilon-greedy with incremental mean estimates."""

import random


class Policy:
    def __init__(self, n_arms: int, horizon: int):
        self.n = n_arms
        self.eps = 0.1
        self.counts = [0] * n_arms
        self.values = [0.0] * n_arms

    def select(self) -> int:
        if random.random() < self.eps:
            return random.randrange(self.n)
        return max(range(self.n), key=lambda a: self.values[a])

    def update(self, arm: int, reward: float) -> None:
        self.counts[arm] += 1
        self.values[arm] += (reward - self.values[arm]) / self.counts[arm]
