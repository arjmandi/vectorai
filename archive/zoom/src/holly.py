"""Integer reference for a rectangular grid of start and last-word marginals."""

from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np

from .guten import check


def corners(n, step, a, b):
    """The last argument is exclusive. No caller needs a partially observed pair."""
    check(0 <= a < b <= n and step > 0)
    A = a // step * step
    G = (b - 1) // step * step
    return A, min(A + step, n), G, min(G + step, n)


def enclosure(h, n, step, a, b):
    A, C, G, B = corners(n, step, a, b)
    # It suffices to consult eight stored measurements.
    x, y, z = h(C, b), h(a, G), h(C, G)
    r, s, t = h(a, B), h(A, b), h(A, B)
    lo = max(x + y - z, r + s - t)
    hi = min(r - h(C, B) + x, s - h(A, G) + y)
    check(0 <= lo <= hi)
    return int(lo), int(hi)


def verify(p, width):
    check(p.ndim == 2 and p.shape[0] == p.shape[1] and len(p) > 0 and width > 0)
    check(p.dtype.kind in "iu" and (p >= 0).all() and int(p.max()) < (1 << 54))
    check(sum(map(int, p.flat)) < (1 << 58))
    a, b = np.nonzero(p)
    check((a <= b).all() and (b - a < width).all())


def mass(p):
    z = np.zeros((len(p) + 1, len(p) + 1), np.int64)
    z[:-1, 1:] = np.cumsum(np.cumsum(p[::-1], axis=0, dtype=np.int64)[::-1], axis=1)
    return z


def signature(p, step):
    """Two endpoint marginals of each cell pair. No partial joint entry is retained."""
    check(step > 0 and p.ndim == 2)
    a = np.arange(0, len(p), step)
    return (np.add.reduceat(p, a, axis=1).tobytes(), np.add.reduceat(p, a, axis=0).tobytes())


def exists(width, s, e, m):
    """For the equal-quantile construction a legal pair is required at every atom."""
    check(m > 0 and s <= e < s + width)


def couple(first, last, width):
    """The monotone coupling, allowing integer masses and zero rows."""
    check(first.ndim == 1 and last.shape == first.shape and len(first) > 0)
    check(first.dtype.kind in "iu" and last.dtype.kind in "iu")
    check((first >= 0).all() and (last >= 0).all())
    check(sum(map(int, first)) == sum(map(int, last)) < (1 << 58))
    a = first.astype(np.int64)
    b = last.astype(np.int64)
    result = []
    i = j = 0
    while i < len(a) and j < len(b):
        if not a[i]:
            i += 1
        elif not b[j]:
            j += 1
        else:
            m = int(min(a[i], b[j]))
            exists(width, i, j, m)
            result.append((i, j, m))
            a[i] -= m
            b[j] -= m
    check(not a.any() and not b.any())
    check(len(result) <= max(0, np.count_nonzero(first) + np.count_nonzero(last) - 1))
    return result


def extreme(p, step, width):
    verify(p, width)
    n = len(p)
    check(step > 0)
    out = np.zeros_like(p, dtype="i8")
    for a in range(0, n, step):
        for b in range(0, n, step):
            block = p[a : a + step, b : b + step]
            if not block.any():
                continue
            x, y = np.zeros((2, n), dtype="i8")
            x[a : a + step] = block.sum(1)
            y[b : b + step] = block.sum(0)
            for s, e, t in couple(x, y, width):
                out[s, e] += t
    check(signature(p.astype("i8"), step) == signature(out, step))
    verify(out, width)
    return out


@dataclass(frozen=True)
class Sheet:
    n: int
    step: int
    edges: dict

    @classmethod
    def write(cls, p, step, width):
        verify(p, width)
        check(step > 0)
        h = mass(p)
        n = len(p)
        values = {
            (i, j): int(h[i, j])
            for i in range(n)
            for j in range(i + 1, n + 1)
            if i % step == 0 or j % step == 0 or j == n
        }
        return cls(n, step, values)

    def edge(self, i, j):
        check(0 <= i <= self.n and 0 <= j <= self.n)
        if i >= j:
            return 0
        check((i, j) in self.edges)
        return self.edges[i, j]

    def bounds(self, a, b):
        return enclosure(self.edge, self.n, self.step, a, b)


def menu(n):
    """Matrix of maximal physical runs for each subset of the n words."""
    runs = [(i, j) for i in range(n) for j in range(i + 1, n + 1)]
    on = np.zeros((1 << n, len(runs)), dtype="i8")
    for x in range(1 << n):
        mask = (x >> np.arange(n)) & 1
        change = np.diff(np.r_[0, mask, 0])
        for i, j in zip(np.flatnonzero(change > 0), np.flatnonzero(change < 0), strict=True):
            on[x, runs.index((i, j))] = 1
    return runs, on


def legal(n, width, weight):
    cells = [(i, j) for i in range(n) for j in range(i, min(i + width, n))]
    for t in range(weight + 1):
        for indices in combinations_with_replacement(range(len(cells)), t):
            p = np.zeros((n, n), "i8")
            for ix in indices:
                p[cells[ix]] += 1
            yield p


def exhaustive(n, width, weight, steps=(8, 4, 2, 1)):
    """All legal integer distributions, grouped without using the unobserved joint table."""
    check(1 <= n <= 6 and 1 <= width <= n and 0 <= weight <= 6)
    check(
        steps[-1] == 1
        and all(k > 0 for k in steps)
        and all(a > b and a % b == 0 for a, b in zip(steps[:-1], steps[1:], strict=True))
    )
    runs, on = menu(n)
    distributions = list(legal(n, width, weight))
    incidence = np.array(
        [[[int(left <= s <= e < r) for e in range(n)] for s in range(n)] for left, r in runs], "i8"
    )

    def options(p):
        return on @ (incidence.reshape(len(runs), -1) @ p.ravel())

    actual = np.array([options(p) for p in distributions])
    prev_lo = np.zeros_like(actual)
    prev_hi = np.full_like(actual, weight)
    results = []
    for step in steps:
        groups = {}
        for i, p in enumerate(distributions):
            groups.setdefault(signature(p, step), []).append(i)
        slack = ambiguous = multiple = capped = 0
        for ids in groups.values():
            p = distributions[ids[0]]
            possible = actual[ids]
            estimate = Sheet.write(p, step, width)
            lo, hi = (on @ np.array([estimate.bounds(a, b) for a, b in runs])).T
            # Upper bounds on disjoint runs can require incompatible pairings.
            capped += int(np.sum(hi > p.sum()))
            hi = np.minimum(hi, p.sum())
            check(np.array_equal(lo, possible.min(axis=0)))
            check((hi >= possible.max(axis=0)).all())
            check(np.array_equal(options(extreme(p, step, width)), lo))
            check((lo >= prev_lo[ids]).all() and (hi <= prev_hi[ids]).all())
            prev_lo[ids] = lo
            prev_hi[ids] = hi
            slack += int(np.sum(hi > possible.max(axis=0)))
            ambiguous += int(np.sum(lo < possible.max(axis=0)))
            multiple += int(len(ids) > 1)
        results.append(
            dict(
                words=n,
                width=width,
                weight=weight,
                step=step,
                laws=len(distributions),
                records=len(groups),
                multiple=multiple,
                classified=len(distributions) * (1 << n),
                queries=len(groups) * (1 << n),
                ambiguous=ambiguous,
                loose=slack,
                capped=capped,
            )
        )
    check(np.array_equal(prev_lo, actual) and np.array_equal(prev_hi, actual))
    return results
