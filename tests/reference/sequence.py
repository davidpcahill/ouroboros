"""Reference improvement: mixture of order-0..3 context models (used in tests)."""


class Model:
    def __init__(self, alphabet_size):
        self.k = alphabet_size
        self.hist = []
        self.tables = [dict() for _ in range(4)]
        self.weights = [1.0] * 4
        self.last = None

    def _dist(self, order):
        if len(self.hist) < order:
            return None
        ctx = tuple(self.hist[len(self.hist) - order:])
        c = self.tables[order].get(ctx)
        if c is None:
            return [1.0 / self.k] * self.k
        tot = sum(c) + 0.4 * self.k
        return [(v + 0.4) / tot for v in c]

    def predict(self):
        dists = [self._dist(o) for o in range(4)]
        self.last = dists
        out = [0.0] * self.k
        wsum = sum(w for w, d in zip(self.weights, dists) if d)
        for w, d in zip(self.weights, dists):
            if d:
                for i in range(self.k):
                    out[i] += w / wsum * d[i]
        return out

    def update(self, symbol):
        if self.last:
            for o, d in enumerate(self.last):
                if d:
                    self.weights[o] = 0.98 * self.weights[o] * d[symbol] / (1.0 / self.k) ** 0 + 1e-6
            s = sum(self.weights)
            self.weights = [w / s for w in self.weights]
        for o in range(4):
            if len(self.hist) >= o:
                ctx = tuple(self.hist[len(self.hist) - o:])
                c = self.tables[o].setdefault(ctx, [0] * self.k)
                c[symbol] += 1
        self.hist.append(symbol)
        if len(self.hist) > 8:
            self.hist.pop(0)
