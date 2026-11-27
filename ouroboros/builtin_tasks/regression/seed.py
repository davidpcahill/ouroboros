"""Baseline: linear least squares with a tiny ridge penalty."""


def _solve(a, b):
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        p = m[col][col] or 1e-12
        for r in range(col + 1, n):
            f = m[r][col] / p
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / (m[r][r] or 1e-12)
    return x


def fit(X, y):
    rows = [[1.0] + list(x) for x in X]
    d = len(rows[0])
    lam = 1e-3
    a = [[sum(r[i] * r[j] for r in rows) + (lam if i == j else 0.0) for j in range(d)] for i in range(d)]
    b = [sum(r[i] * t for r, t in zip(rows, y)) for i in range(d)]
    w = _solve(a, b)

    def predict(x_new):
        return [w[0] + sum(wi * xi for wi, xi in zip(w[1:], x)) for x in x_new]

    return predict
