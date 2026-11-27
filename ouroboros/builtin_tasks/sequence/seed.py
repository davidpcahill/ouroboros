"""Baseline: adaptive unigram frequencies (Krichevsky-Trofimov estimator)."""


class Model:
    def __init__(self, alphabet_size: int):
        self.counts = [0.5] * alphabet_size

    def predict(self):
        total = sum(self.counts)
        return [c / total for c in self.counts]

    def update(self, symbol: int) -> None:
        self.counts[symbol] += 1.0
