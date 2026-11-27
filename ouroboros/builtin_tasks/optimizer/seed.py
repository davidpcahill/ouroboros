"""Baseline: plain gradient descent with a fixed, conservative step size."""


class Optimizer:
    def __init__(self, dim: int, budget: int):
        self.lr = 0.001

    def step(self, x, loss, grad):
        return [xi - self.lr * gi for xi, gi in zip(x, grad)]
