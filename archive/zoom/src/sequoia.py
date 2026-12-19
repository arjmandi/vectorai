"""Rectangular charges, exact exchange of two groups and verifiable shape bounds."""

from dataclasses import dataclass
from functools import lru_cache
from heapq import heappush, heapreplace
from itertools import product
from math import ceil

import numpy as np

from .aspen import FF, WIDTH
from .rowan import check

C = 4 * WIDTH**2 + 2 * WIDTH * FF
BATCH = (4, 8, 16, 32, 64, 128)
ALIGN = (1, 8, 16)
LEVELS = (1, 2, 4, 8, 16)
SCALE = 2**34


def terms(x, y, t):
    return (
        2 * WIDTH**2 * x,
        (6 * C - 2 * WIDTH**2 + 2 * t * WIDTH) * y,
        2 * WIDTH * x * y,
        10 * WIDTH * y * y,
    )


def cost(x, y, t, flat):
    return sum(terms(x, y, t)[2 if flat else 0 :])


def repair(pairs, t, flat):
    """Return one optimal local partition of two groups. Inputs are rounded widths."""
    n = len(pairs)
    check(n > 0 and n % 2 == 0)
    b = n // 2
    byx = sorted(range(n), key=lambda j: pairs[j])
    byy = sorted(range(n), key=lambda j: pairs[j][::-1])
    max_x = pairs[byx[-1]][0]
    max_y = pairs[byy[-1]][1]
    roof = cost(max_x, max_y, t, flat)
    # First charge the entire outer rectangle, then find the smallest inner one.
    heap = []
    best = None
    for j in byx:
        x, y = pairs[j]
        if len(heap) < b:
            heappush(heap, -y)
        elif -heap[0] > y:
            heapreplace(heap, -y)
        if len(heap) == b:
            candidate = (roof + cost(x, -heap[0], t, flat), 0, x, -heap[0])
            if best is None or candidate < best:
                best = candidate
    # Second placement: make one group broad and the other tall.
    other = pairs[byx[b - 1]][0]
    for k in range(n - 1, b - 2, -1):
        x, y = pairs[byy[k]]
        if k == n - 1 or pairs[byy[k + 1]][1] != y:
            candidate = (cost(max_x, y, t, flat) + cost(other, max_y, t, flat), 1, other, y)
            best = min(best, candidate)
        other = max(other, x)
    price, side, x, y = best
    if not side:
        a = [j for j in byx if pairs[j][0] <= x and pairs[j][1] <= y][:b]
    else:
        a = [j for j in byx if pairs[j][1] > y]
        a.extend([j for j in byx if pairs[j][1] <= y][: b - len(a)])
    used = set(a)
    out = a + [j for j in byx if j not in used]
    check(len(used) == b and len(out) == n)
    return b * price, out


def shape(order, n, b):
    v = np.asarray(order)
    check(
        v.shape == (n,)
        and v.dtype.kind in "iu"
        and np.array_equal(np.sort(v), np.arange(n))
        and n % b == 0
    )
    return v.reshape(-1, b)


@dataclass(frozen=True)
class Stage:
    sizes: np.ndarray
    t: int
    align: int
    flat: bool

    def __post_init__(self):
        a = self.sizes
        check(
            a.ndim == 2
            and a.shape[0] > 0
            and a.shape[1] == 2
            and a.dtype.kind == "i"
            and a.dtype.itemsize == 8
            and (a > 0).all()
            and (a[:, 0] >= a[:, 1]).all()
            and self.t in (0, 1)
            and self.align > 0
        )

    @property
    def rounded(self):
        return ((self.sizes + self.align - 1) // self.align) * self.align

    @property
    def constant(self):
        return int(sum(terms(*self.sizes.T, self.t)[:2]).sum()) if self.flat else 0

    @property
    def vectors(self):
        z = terms(*self.rounded.T, self.t)
        return np.stack(z[2 if self.flat else 0 :], axis=1)

    @property
    def ideal(self):
        return int(cost(*self.sizes.T, self.t, False).sum())

    def work(self, order, b):
        idx = shape(order, len(self.sizes), b)
        x, y = self.rounded[idx].max(1).T
        return self.constant + b * int(cost(x, y, self.t, self.flat).sum())

    def sorts(self):
        x, y = self.rounded.T
        z = self.vectors.sum(1)
        return dict(
            incoming=np.lexsort((y, x)), outgoing=np.lexsort((x, y)), scalar=np.lexsort((x, z))
        )

    def improve(self, order, b, rounds=2):
        groups = shape(order, len(self.sizes), b).copy()
        sizes = [tuple(v) for v in self.rounded.tolist()]
        before = self.work(order, b)
        tally = before
        changed = 0

        def value(group):
            return b * cost(
                max(sizes[i][0] for i in group), max(sizes[i][1] for i in group), self.t, self.flat
            )

        for _ in range(rounds):
            total = 0
            for parity in (0, 1):
                for j in range(parity, len(groups) - 1, 2):
                    a, c = groups[j], groups[j + 1]
                    old = value(a) + value(c)
                    raw = np.concatenate((a, c))
                    v = [sizes[i] for i in raw]
                    if len(set(v)) == 1:
                        continue
                    fee, perm = repair(v, self.t, self.flat)
                    check(fee <= old)
                    if fee < old:
                        a[:], c[:] = raw[perm[:b]], raw[perm[b:]]
                        tally += fee - old
                        total += 1
            changed += total
            if total == 0:
                break
        result = groups.ravel()
        check(self.work(result, b) == tally <= before)
        return result, changed

    def candidates(self, base, b, rounds=2):
        choices = {"same": base, **self.sorts()}
        values = {k: self.work(v, b) for k, v in choices.items()}
        k = min(values, key=values.get)
        best, count = self.improve(choices[k], b, rounds)
        values["repair"] = self.work(best, b)
        choices["repair"] = best
        return choices, values, count


@lru_cache(maxsize=24)
def rays(d, q):
    check(2 <= d <= 4 and q >= 1)
    raw = [(*u, q - sum(u)) for u in product(range(q + 1), repeat=d - 1) if sum(u) <= q]
    return np.array(raw, dtype=np.int64)


def sorted_bound(v, b):
    n = len(v)
    check(b > 0 and n % b == 0)
    return b * np.sort(v, axis=0)[b - 1 :: b].sum(axis=0)


def ceildiv(x, y):
    return -(-x // y)


def certificate(v, b, q):
    """Floor feasible masses, then use remaining resources on axes. Repair dual separately."""
    from scipy.optimize import linprog

    d = v.shape[1]
    z = rays(d, q)
    check(v.dtype == np.int64 and (v >= 0).all() and int(v.max()) * q * len(v) < 2**62)
    single = sorted_bound(v, b)
    values = sorted_bound(v @ z.T, b)
    if q == 1:
        s = int(single.sum())
        return s, s, d, 0
    scale = int(values.max())
    check(scale > 0)
    result = linprog(
        -values.astype(float) / scale, A_ub=z.T, b_ub=np.ones(d), bounds=(0, None), method="highs"
    )
    check(result.success)
    raw = np.maximum(0.0, result.x)
    frac = np.floor(raw * SCALE / max(1.0, np.max(z.T @ raw))).astype("i8")
    remaining = SCALE - z.T @ frac
    check((remaining >= 0).all())
    lower = sum(int(a) * int(c) for a, c in zip(frac, values, strict=True) if a)
    lower += sum(int(u) * int(c) for u, c in zip(remaining, single, strict=True))
    lower = ceildiv(lower, SCALE)
    prices = np.array([max(0, ceil(-p * scale)) for p in result.ineqlin.marginals], dtype=np.int64)
    debt = max(0, int(np.max(values - z @ prices)))
    prices += ceildiv(debt, q)
    high = int(prices.sum())
    check((z @ prices >= values).all() and int(single.sum()) <= lower <= high)
    return lower, high, int(np.count_nonzero(frac)), debt


def bound(stage, b, q):
    lo, hi, active, repair_cost = certificate(stage.vectors, b, q)
    return dict(
        level=q,
        rays=len(rays(stage.vectors.shape[1], q)),
        active=active,
        dual_repair=repair_cost,
        lower=lo + stage.constant,
        upper_lp=hi + stage.constant,
    )
