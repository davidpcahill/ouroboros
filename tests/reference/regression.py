"""Reference improvement: RBF kernel ridge regression (used in tests)."""
import math


def _solve(a, b):
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            if f:
                rr, rc = m[r], m[col]
                for c in range(col, n + 1):
                    rr[c] -= f * rc[c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


def fit(X, y, gamma=0.35, lam=0.02):
    n = len(X)
    mean = sum(y) / n
    k = lambda a, b: math.exp(-gamma * sum((p - q) ** 2 for p, q in zip(a, b)))
    K = [[k(X[i], X[j]) + (lam if i == j else 0.0) for j in range(n)] for i in range(n)]
    alpha = _solve(K, [t - mean for t in y])

    def predict(xn):
        return [mean + sum(a * k(x, xi) for a, xi in zip(alpha, X)) for x in xn]

    return predict
