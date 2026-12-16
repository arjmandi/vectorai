"""Certified position-overlap maximization with a variable number of stored moments."""

from dataclasses import dataclass
from math import isqrt, lcm

import numpy as np

from .beacon import require
from .native import extension

S = 1 << 17
TOTAL = 1 << 25
DIRECT = 1 << 31
WIDTHS = (1, 2, 3, 4, 6, 8, 12)
MODES = ("adi", "linear")
CAP = 30


def pivots(k, h):
    """First shift near sqrt(k). Thereafter annihilate the largest residual coordinate."""
    require(1 <= h <= k <= 512, "Invalid pivot count")
    r = np.arange(1, k + 1, dtype=float)
    product = np.ones(k)
    poles = []
    columns = []
    for j in range(h):
        c = int(np.abs(product).argmax()) + 1 if j else (isqrt(4 * k) + 1) // 2
        require(c not in poles, "Duplicate shift")
        columns.append(2 * np.sqrt(float(c)) * product / (r + c))
        product *= (r - c) / (r + c)
        poles.append(c)
    return np.column_stack(columns), product, poles


def interpolation(k, h):
    """Split at the largest relative interpolation error for a one-position truth."""
    require(2 <= h <= k <= 512, "Invalid interpolation width")
    nodes = [1, k]
    while len(nodes) < h:
        choices = []
        for a, b in zip(nodes[:-1], nodes[1:], strict=True):
            for m in range(a + 1, b):
                choices.append(((b - m) * (m - a) / ((a + 1) * (b + 1)), -m))
        nodes.append(-max(choices)[1])
        nodes.sort()
    lengths = np.arange(1, k + 1)[:, None]
    columns = 2.0 / (lengths + np.array(nodes))
    lookup = np.zeros_like(columns)
    for t, (a, b) in enumerate(zip(nodes[:-1], nodes[1:], strict=True)):
        m = np.arange(a, b + 1)
        lookup[m - 1, t] = (b - m) / (b - a)
        lookup[m - 1, t + 1] = (m - a) / (b - a)
    return columns, lookup, nodes


@dataclass(frozen=True)
class Kernel:
    left: np.ndarray
    right: np.ndarray
    ratio: np.ndarray
    mode: str
    poles: tuple

    @property
    def k(self):
        return len(self.left)

    @property
    def width(self):
        return self.right.shape[1]

    @property
    def scale(self):
        return DIRECT if self.mode == "dense" else S * S

    def check(self):
        require(
            self.mode in (*MODES, "dense")
            and all(t.dtype == np.int64 for t in (self.left, self.right, self.ratio)),
            "Unknown kernel",
        )
        expected = extension("dice").bounds(self.left, self.right)
        require(np.array_equal(expected, self.ratio), "Incorrect ratio certificate")
        a = np.arange(1, self.k + 1)
        matrix = self.right @ self.left.T if self.mode != "dense" else self.right
        c = (a[:, None] + a) * matrix
        require(
            np.array_equal(expected, np.column_stack([c.min(1), c.max(1)]))
            and (expected[:, 0] > 0).all()
            and (expected[:, 1] <= 4 * self.scale).all(),
            "Invalid relative error",
        )
        return self

    def project(self, w, p):
        return extension("dice").project(w, p, self.left)

    def decode(self, z, p):
        return extension("dice").read(z, p, self.left, self.right)

    def replay(self, w, p):
        return self.decode(self.project(w, p), p)


def kernel(mode, k, h=0):
    require(
        type(k) is int and type(h) is int and 1 <= k <= 512 and mode in (*MODES, "dense"),
        "Unknown transform",
    )
    if mode == "dense":
        require(h == 0, "Direct transform is full width")
        r = np.arange(1, k + 1, dtype=np.int64)
        left = np.empty((k, 0), dtype=np.int64)
        right = 2 * DIRECT // (r + r[:, None])
        poles = []
    else:
        require(1 <= h <= k, "Unknown rank")
        if mode == "adi" or h == 1:
            a, _, poles = pivots(k, h)
            b = a
        else:
            a, b, poles = interpolation(k, h)
            # Balance overestimation near short truths and underestimation at long ones.
            u = np.arange(1, k + 1, dtype=float)
            low = (b @ a[-1]) * (u + k) * 0.5
            high = (b @ a[0]) * (u + 1) * 0.5
            b = b * (2.0 / (low + high))[:, None]
        left = np.rint(S * a).astype(np.int64)
        right = np.rint(S * b).astype(np.int64)
    rc = extension("dice").bounds(left, right)
    return Kernel(left, right, rc, mode, tuple(poles)).check()


def kernels(k=CAP, widths=WIDTHS):
    return {
        "dense": kernel("dense", k),
        **{f"{mode}_{h}": kernel(mode, k, h) for h in widths for mode in MODES},
    }


def verify_decision(table, p):
    require(
        table.dtype == np.int64
        and table.shape == (len(p) - 1, 8)
        and (table[:, 0] >= 0).all()
        and (table[:, 0] < table[:, 1]).all()
        and (table[:, 1] <= np.diff(p)).all()
        and (table[:, 3] > 0).all()
        and (table[:, 4] > 0).all()
        and (table[:, 6] > 0).all()
        and (table[:, 5] >= -1).all()
        and (table[:, 7] >= 0).all(),
        "Invalid decision",
    )
    for v in table.tolist():
        valid = v[3] * v[6] > v[4] * v[5]
        require(int(valid) == v[2] and ((v[5] < 0) == (v[7] == 0)), "Incorrect separation flag")
    return table


def exact(w, p):
    k = w.shape[1]
    require(1 <= k <= 30, "Full integer comparison supports lengths up to 30")
    ref = extension("dice").reference(kernel("dense", k).project(w, p), p)
    den = lcm(*range(1, 2 * k + 1))
    require((ref[:, 2] >= 1).all(), "No maximizer")
    return ref, den


def numerator(x):
    return (int(x[3]) << 56) + int(x[4])


def slow(w):
    """Exact Python integers without a coverage table. Intended for tiny unit tests."""
    n, k = w.shape
    den = lcm(*range(1, 2 * k + 1))
    candidates = []
    true = [(int(i), int(i + j + 1), int(w[i, j])) for i, j in zip(*np.nonzero(w), strict=True)]
    for m in range(1, min(n, k) + 1):
        for a in range(n - m + 1):
            score = sum(
                2 * q * max(0, min(a + m, j) - max(a, i)) * (den // (m + j - i)) for i, j, q in true
            )
            candidates.append((score, -m, -a))
    best, width, start = max(candidates)
    return (-start, -start - width, sum(z[0] == best for z in candidates), best)
