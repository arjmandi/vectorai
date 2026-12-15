"""Causal document memory. The stream retains sparse passage responses, no answers."""

import numpy as np
from scipy.sparse import csr_matrix

TOP = 96
BETA = 0.75
STAT = 9
WIDTH = 4


def scaled(y):
    rel = np.maximum(0, y - y.mean(1, keepdims=True))
    return rel / np.maximum(rel.max(axis=1, keepdims=True), 1e-6)


def stimulus(x, d=None, v=None):
    """Strength of the *current* question, normalized independently inside each row."""
    bm = scaled(x[..., 4])
    tf = scaled(x[..., 10])
    wm = scaled(x[..., 16])
    ch = scaled(x[..., 28])
    if d is None and v is None:
        return np.stack((bm, tf, wm, ch), -1)
    if d is None or v is None:
        raise ValueError("Both expensive signals are required")
    return np.stack(((bm + wm) * 0.5, tf, scaled(d[..., 0]), scaled(v.sum(-1, dtype="f"))), -1)


def encoding(current):
    """Keep up to 96 addresses and their normalized positive responses."""
    if current.ndim != 2 or current.shape[1] != WIDTH or not np.isfinite(current).all():
        raise ValueError("Check current stimulus")
    if len(current) == 0 or current.min() < 0 or current.max() > 1.00001:
        raise ValueError("Invalid features")
    s = current.mean(axis=1)
    ids = np.argsort(-s, kind="stable")[:TOP]
    response = s[ids].astype("d") ** 3
    if response.sum() == 0:
        response = np.ones_like(response)
    response /= response.sum()
    return ids.astype(np.int32), response.astype("f")


def solve(a, x, beta=BETA, dense=False):
    """Y=PZ*, Z'=(1-beta)X + beta PZ - Z. Right and left factors use known history."""
    h, n = a.shape
    if n != len(x) or not 0 <= beta < 1 or h < 1:
        raise ValueError("Check response operator")
    den = np.asarray(a.sum(0)).reshape(-1) + 0.35 * h / n
    b = a.T.multiply((1 / den)[:, None]).tocsr()
    y = a @ x
    if dense:
        p = (b @ a).toarray()
        return p @ x, p @ np.linalg.solve(np.eye(n) - beta * p, (1 - beta) * x)
    system = (a @ b).toarray()
    field = np.linalg.solve(np.eye(h) - beta * system, (1 - beta) * y)
    return b @ y, b @ field


class Memory:
    def __init__(self, n, shuffle=None):
        if not isinstance(n, (int, np.integer)) or n < 1 or n >= 2**31:
            raise ValueError("Invalid number of passages")
        if shuffle is not None:
            shuffle = np.asarray(shuffle)
            if shuffle.dtype.kind not in "iu" or not np.array_equal(np.sort(shuffle), np.arange(n)):
                raise ValueError("Expected permutation")
        self.shuffle = shuffle
        self.n = n
        self.ids = []
        self.rows = []
        self.stat = np.zeros((n, 7), dtype="d")

    @property
    def nbytes(self):
        return self.stat.nbytes + sum(a.nbytes for a in self.ids) + sum(v.nbytes for v in self.rows)

    def prior(self):
        s = self.stat
        n = len(self.ids)
        count = np.maximum(s[:, 3], 1)
        return np.column_stack(
            (
                s[:, 0],
                s[:, 1],
                s[:, 2],
                s[:, 3],
                s[:, 4],
                s[:, 5],
                s[:, 6],
                s[:, 1] / count,
                np.full(self.n, n),
            )
        ).astype("f")

    def operator(self):
        if not self.rows:
            raise ValueError("Empty history")
        idx = np.stack(self.ids)
        aa = np.stack(self.rows).astype("d")
        # Restore exact unit row sums after writing the float32 weights.
        aa = aa / aa.sum(axis=1, keepdims=True)
        ptr = np.arange(len(idx) + 1, dtype=int) * idx.shape[1]
        return csr_matrix((aa.ravel(), idx.ravel(), ptr), shape=(len(idx), self.n))

    def observe(self, x):
        if len(x) != self.n:
            raise ValueError("Mismatched edition")
        ids, mass = encoding(x)
        if self.shuffle is not None:
            ids = self.shuffle[ids].astype("i4")
        self.ids.append(ids)
        self.rows.append(mass)
        s = self.stat
        s[ids, 0] = np.maximum(s[ids, 0], mass)
        s[ids, 1] += mass
        s[:, 2] *= 0.9
        s[ids, 2] += mass
        s[ids, 3] += 1
        s[ids[:8], 4] += 1
        s[ids[:1], 5] += 1
        s[ids, 6] += np.square(mass)

    def read(self, x):
        if len(x) != self.n:
            raise ValueError("Mismatched edition")
        prior = self.prior()
        if not self.rows:
            empty = np.zeros_like(x, "f")
            return prior, empty, empty.copy()
        once, flow = solve(self.operator(), x.astype("d"))
        return prior, once.astype("f"), flow.astype("f")


def sequence(z, order=None, shuffle=None):
    n, m, d = z.shape
    order = np.arange(n) if order is None else np.asarray(order)
    if order.dtype.kind not in "iu" or not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError("Invalid stream")
    out = [np.empty((n, m, width), "f") for width in (STAT, d, d)]
    bank = Memory(m, shuffle)
    for i in order:
        x = z[i]
        # Inspect the old state and only then append the current question.
        prior, once, flow = bank.read(x)
        out[0][i], out[1][i], out[2][i] = prior, once, flow
        bank.observe(x)
    return out, bank.nbytes


def enrich(local, inputs, key):
    if key == "local":
        return local
    a, b, c = inputs
    if key == "stat":
        return np.concatenate([local, a], -1)
    if key not in ("once", "flow"):
        raise ValueError("Unknown use of history")
    return np.concatenate([local, a, b if key == "once" else c], -1)
