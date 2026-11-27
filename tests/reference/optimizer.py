"""Reference improvement: Adam with a decaying step (used in tests)."""
import math


class Optimizer:
    def __init__(self, dim, budget):
        self.m = [0.0] * dim
        self.v = [0.0] * dim
        self.t = 0
        self.budget = budget

    def step(self, x, loss, grad):
        self.t += 1
        b1, b2, lr = 0.9, 0.999, 0.05 * (1 - self.t / (self.budget + 1)) + 1e-3
        out = []
        for i, (xi, g) in enumerate(zip(x, grad)):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * g * g
            mh = self.m[i] / (1 - b1 ** self.t)
            vh = self.v[i] / (1 - b2 ** self.t)
            out.append(xi - lr * mh / (math.sqrt(vh) + 1e-8))
        return out
