"""Acyclic relevance paths, continuous visibility and truncated gradient credits."""

from dataclasses import dataclass
from itertools import combinations, product

import numpy as np

LIMITS = (200, 400, 800)
WIDTH = (1, 2, 4)


def check(valid):
    if not valid:
        raise ValueError("Check path probabilities, limits or positions")


def bitset(sequence):
    return sum(1 << int(i) for i in sequence)


def indices(mask, n):
    check(0 <= mask < 1 << n)
    return tuple(i for i in range(n) if int(mask) & (1 << i))


@dataclass(frozen=True)
class Path:
    start: np.ndarray
    step: np.ndarray
    stop: np.ndarray

    def __post_init__(self):
        a, b, e = self.start, self.step, self.stop
        n = len(a)
        check(n > 0 and a.shape == e.shape == (n,) and b.shape == (n, n))
        check(all(np.isfinite(v).all() and (v >= 0).all() for v in (a, b, e)))
        check(np.max(np.tril(b)) == 0.0 and abs(a.sum() - 1) < 1e-10)
        check(np.max(abs(b.sum(1) + e - 1)) < 1e-10)

    def inputs(self, x):
        z = np.asarray(x, float)
        check(z.shape == self.start.shape and np.all((0 <= z) & (z <= 1)))
        return z

    def prob(self, items):
        if not len(items):
            return 0.0
        check(
            0 <= items[0]
            and items[-1] < len(self.start)
            and all(j > i for i, j in zip(items, items[1:], strict=False))
        )
        p = self.start[items[0]]
        for k in range(1, len(items)):
            p *= self.step[items[k - 1], items[k]]
        return p * self.stop[items[-1]]

    def solve(self, visible):
        x = self.inputs(visible)
        a, b, e = self.start, self.step, self.stop
        u = a.astype(float, copy=True)
        v = e.astype(float, copy=True)
        for i in range(len(x)):
            u[i + 1 :] += u[i] * x[i] * b[i, i + 1 :]
        for j in reversed(range(len(x))):
            v[:j] += v[j] * x[j] * b[:j, j]
        y = float((u * x) @ e)
        check(abs(y - (a * x) @ v) < 2e-10)
        return y, u * v

    def completion(self, items):
        x = np.zeros(len(self.start))
        x[list(items)] = 1
        return self.solve(x)[0]

    def partial(self, visible, t):
        """Stable finite time solution via the probability of at least k arrivals."""
        from scipy.special import gammainc

        x = self.inputs(visible)
        check(t >= 0 and np.isfinite(t))
        p = self.start * x
        finished = 0.0
        for k in range(1, len(x) + 1):
            finished += (p @ self.stop) * gammainc(k, t)
            p = (p @ self.step) * x
        return finished

    def credits(self, d=4, allow=None):
        n = len(self.start)
        check(1 <= d <= 64)
        inside = np.ones(n) if allow is None else self.inputs(allow)
        check(np.all((inside == 0) | (inside == 1)))
        left = [self.start * inside]
        right = [self.stop * inside]
        for _ in range(1, d):
            left.append((left[-1] @ self.step) * inside)
            right.append((self.step @ right[-1]) * inside)
        return sum(left[i] * right[j] / (i + j + 1) for i in range(d) for j in range(d - i))

    def matrix(self):
        return np.ascontiguousarray(np.vstack([self.start, self.step, self.stop]), dtype="d")


def search_small(path, words, limits=LIMITS):
    """Independent exhaustive reference for small inputs. Includes every nested triple."""
    n = len(words)
    check(n == len(path.start) and n <= 10 and min(words) >= 1)
    check(len(limits) == 3 and list(limits) == sorted(limits) and min(limits) >= 0)
    scores = {}
    groups = []
    for count, budget in zip(WIDTH, limits, strict=True):
        group = []
        for k in range(min(count, n) + 1):
            for entries in combinations(range(n), k):
                total = sum(int(words[i]) for i in entries)
                m = bitset(entries)
                if total <= budget:
                    group.append((m, total))
                    if m not in scores:
                        scores[m] = path.completion(entries)
        groups.append(group)
    best = None
    for (a, x), (b, y), (c, z) in product(*groups):
        if not (a & ~b or b & ~c):
            point = (-(scores[a] + scores[b] + scores[c]), x + y + z, a, b, c)
            if best is None or point < best:
                best = point
    return -best[0], best[2:], len(groups[-1])


def solve(paths, words, limits=LIMITS, screen=True):
    from .native import extension

    packed = np.stack([m.matrix() for m in paths])
    w = np.asarray(words)
    h = np.asarray(limits)
    check(
        w.dtype.kind in "iu"
        and h.dtype.kind in "iu"
        and np.all(w > 0)
        and np.all(w <= 1e7)
        and np.all(h >= 0)
        and np.all(h <= 1e9)
    )
    return extension("fable").solve(
        packed, np.ascontiguousarray(w, "i"), np.ascontiguousarray(h, "i"), screen
    )
