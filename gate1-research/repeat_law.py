"""An exchangeable model for repeated directions in a paid region. No source map."""

import math

import numpy as np


def normalize(a):
    return a / a.sum(-1, keepdims=True)


def expnorm(logs):
    return normalize(np.exp(logs - logs.max(1, keepdims=True)))


def links(g):
    """Directed edges ordered by destination and their reverse indices."""
    n = len(g)
    groups = {}
    for i, region in enumerate(g):
        groups.setdefault(int(region), []).append(i)
    count = np.asarray([len(groups[int(region)]) - 1 for region in g])
    dst = np.repeat(np.arange(n), count)
    start = np.cumsum(count) - count
    src = np.empty(len(dst), int)
    rev = np.empty_like(src)
    for clique in groups.values():
        idx = np.asarray(clique)
        if len(idx) <= 1:
            continue
        i, j = np.where(~np.eye(len(idx), dtype=bool))
        e = start[idx[i]] + j - (j > i)
        src[e] = idx[j]
        rev[e] = start[idx[j]] + i - (i > j)
    return dst, src, rev, np.flatnonzero(count), start[count > 0], list(groups.values())


class Repeat:
    def __init__(self, g, p, ll, alpha=1.0, dtype="f8"):
        if not alpha > 0 or not np.isfinite(alpha):
            raise ValueError("Positive Dirichlet concentration required")
        self.base = expnorm(np.where(p["valid"][g], p["prior"][g], -np.inf).astype(dtype)) * alpha
        self.likelihood = expnorm(np.where(p["valid"][g], ll, -np.inf).astype(dtype))
        self.dst, self.src, self.rev, self.rows, self.starts, self.cliques = links(g)
        self.local = normalize(self.base * self.likelihood)
        self.initial = self.local[self.src]
        self.calls = 0

    def incoming(self, m):
        out = np.zeros_like(self.base)
        if len(self.rows):
            out[self.rows] = np.add.reduceat(m, self.starts, axis=0)
        return out

    def transfer(self, m):
        self.calls += 1
        counts = self.incoming(m)[self.src] - m[self.rev]
        return normalize(
            self.likelihood[self.src] * (self.base[self.src] + np.maximum(0.0, counts))
        )

    def drift(self, m):
        return self.transfer(m) - m

    def estimate(self, m):
        return normalize(self.likelihood * (self.base + self.incoming(m)))

    def integrate(self, steps=12, depth=6.0):
        x = self.initial.copy()
        dt = depth / steps
        for _ in range(steps):
            a = self.drift(x)
            b = self.drift(x + 0.5 * dt * a)
            c = self.drift(x + 0.5 * dt * b)
            d = self.drift(x + dt * c)
            x += dt / 6 * (a + 2 * (b + c) + d)
        return x

    def predict(self, mode, steps=12):
        if mode == "row":
            return self.local
        if mode == "field":
            return self.estimate(self.integrate(steps))
        if mode == "once":
            return self.estimate(self.initial)
        x = self.initial.copy()
        count, rate = {
            "fast": (6, 1.0),
            "direct": (12, 1.0),
            "damped": (24, 0.5),
            "exact": (24, 0.5),
            "euler": (48, 0.125),
        }[mode]
        for _ in range(count):
            x += rate * self.drift(x)
        out = self.estimate(x)
        if mode == "exact":
            for clique in self.cliques:
                if 2 <= len(clique) <= 9:
                    out[clique] = posterior(self.likelihood[clique], self.base[clique[0]])
        return out


def posterior(likelihood, a):
    """Exact Dirichlet marginals by summing partitions of a small region."""
    m, width = likelihood.shape
    if not 1 <= m <= 9:
        raise ValueError("Small cliques only")
    size = 1 << m
    mask = (np.arange(size)[:, None] >> np.arange(m)) & 1
    product = np.ones((size, width), float)
    for i in range(m):
        product[mask[:, i].astype(bool)] *= likelihood[i]
    terms = (
        product
        * a
        * np.array([math.factorial(max(0, k.bit_count() - 1)) for k in range(size)])[:, None]
    )
    w = terms.sum(1)
    f = np.zeros(size)
    f[0] = 1.0
    for s in range(1, size):
        bit = s & -s
        rest = s ^ bit
        part = rest
        while True:
            f[s] += w[part | bit] * f[rest ^ part]
            if not part:
                break
            part = (part - 1) & rest
    if not f[-1] > 0:
        raise ValueError("Empty partition function")
    return (mask.T @ (terms * f[::-1, None])) / f[-1]
