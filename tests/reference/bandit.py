"""Reference improvement: UCB with a tuned (small) exploration constant."""
import math


class Policy:
    def __init__(self, n_arms, horizon):
        self.n = n_arms
        self.t = 0
        self.counts = [0] * n_arms
        self.means = [0.0] * n_arms

    def select(self):
        self.t += 1
        for a in range(self.n):
            if self.counts[a] == 0:
                return a
        lt = math.log(self.t)
        return max(range(self.n), key=lambda a: self.means[a] + math.sqrt(0.1 * lt / self.counts[a]))

    def update(self, arm, reward):
        self.counts[arm] += 1
        self.means[arm] += (reward - self.means[arm]) / self.counts[arm]
