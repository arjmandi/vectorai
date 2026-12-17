"""Round capacity on every upward set of a two-dimensional shape lattice."""

from dataclasses import dataclass
from functools import cached_property
from math import gcd

import numpy as np

from .rowan import check
from .sequoia import ceildiv, cost

FACTOR = 2**20


def tails(matrix):
    n, m = matrix.shape
    return np.column_stack(
        (np.cumsum(matrix[:, ::-1], axis=1)[:, ::-1], np.zeros(n, dtype=matrix.dtype))
    )


def violate(demand, slots, b, limit=1):
    """Return left-to-right height thresholds of up-sets with largest rounded shortfall."""
    check(
        demand.shape == slots.shape
        and demand.ndim == 2
        and demand.min() >= 0
        and demand.dtype.kind in "iu"
        and b >= 1
    )
    n, m = demand.shape
    amount = tails(demand.astype("i8"))
    bill = tails(slots.astype(float))
    z = np.full((m + 1, b), -np.inf)
    z[m, 0] = 0.0
    heights = np.arange(m + 1)[:, None]
    res = np.arange(b)[None, :]
    back = []
    for q, s in zip(amount, bill, strict=True):
        best = np.maximum.accumulate(z[::-1], axis=0)[::-1]
        point = np.minimum.accumulate(np.where(z == best, heights, m + 1)[::-1], axis=0)[::-1]
        r = (res - q[:, None]) % b
        z = best[heights, r] + (r + q[:, None]) // b - s[:, None]
        back.append(point)
    z += res != 0
    order = np.argsort(-z.ravel(), kind="stable")
    for raw in order[:limit]:
        t, h = divmod(int(raw), b)
        gap = float(z[t, h])
        if not np.isfinite(gap):
            break
        path = []
        for j in range(n - 1, -1, -1):
            path.append(t)
            h = (h - int(amount[j, t])) % b
            t = int(back[j][t, h])
        check((t, h) == (m, 0))
        yield gap, tuple(reversed(path))


@dataclass(frozen=True)
class Case:
    sizes: np.ndarray
    t: int
    flat: bool
    b: int

    @cached_property
    def board(self):
        x, y = self.sizes.T
        a, i = np.unique(x, return_inverse=True)
        c, j = np.unique(y, return_inverse=True)
        d = np.zeros((len(a), len(c)), np.int64)
        np.add.at(d, (i, j), 1)
        return a, c, d

    @property
    def demand(self):
        return self.board[2]

    @property
    def groups(self):
        check(len(self.sizes) % self.b == 0)
        return len(self.sizes) // self.b

    @cached_property
    def index(self):
        d = self.demand
        rows = np.cumsum(d, axis=1)
        cols = np.cumsum(d, axis=0)
        inside = np.cumsum(rows, axis=0)
        return np.nonzero((rows > 0) & (cols > 0) & (inside >= self.b))

    @cached_property
    def boxes(self):
        a, c, _ = self.board
        i, j = self.index
        return np.column_stack((a[i], c[j]))

    @cached_property
    def price(self):
        return self.b * cost(*self.boxes.T, self.t, self.flat)

    @cached_property
    def units(self):
        offset = int(self.price.min())
        unit = gcd(*(int(v) - offset for v in self.price)) or 1
        return offset, unit, (self.price - offset) // unit

    @cached_property
    def required(self):
        return tails(self.demand)

    def cut(self, path):
        n, m = self.demand.shape
        y = np.array(path, dtype=int)
        check(y.shape == (n,) and y.min() >= 0 and y.max() <= m and (np.diff(y) <= 0).all())
        total = int(self.required[np.arange(n), y].sum())
        i, j = self.index
        return (j >= y[i]), ceildiv(total, self.b)

    def to_board(self, values):
        out = np.zeros_like(self.demand, dtype=values.dtype)
        out[self.index] = values
        return out

    def assign(self, counts):
        """Largest required x first. Reserve taller rectangles for items needing them."""
        check(counts.dtype.kind in "iu" and counts.min() >= 0 and counts.sum() == self.groups)
        boxes = np.repeat(self.boxes, counts, axis=0)
        left = np.full(self.groups, self.b)
        groups = [[] for _ in boxes]
        for j in np.argsort(-self.sizes[:, 0], kind="stable"):
            x, y = self.sizes[j]
            ok = np.flatnonzero((left > 0) & (boxes[:, 0] >= x) & (boxes[:, 1] >= y))
            if not len(ok):
                return None
            ix = ok[boxes[ok, 1].argmin()]
            left[ix] -= 1
            groups[ix].append(int(j))
        check((left == 0).all())
        return np.asarray(groups, dtype=np.int64).ravel()

    def charge(self, order):
        n = len(self.sizes)
        check(np.array_equal(np.sort(order), np.arange(n)))
        top = self.sizes[order].reshape(self.groups, self.b, 2).max(1)
        return self.b * int(cost(*top.T, self.t, self.flat).sum())

    def seed(self):
        n, m = self.demand.shape
        # The projections onto the two axes and every single corner and two strips.
        for r in range(n):
            for h in range(m):
                yield (m,) * r + (h,) * (n - r)
                if r * h:
                    yield (h,) * r + (0,) * (n - r)


def certificate(case, bids):
    """Check arbitrary nonnegative integer cut multipliers, independent of any optimizer."""
    offset, g, cent = case.units
    slack = [int(c) * FACTOR for c in cent]
    value = 0
    for path, bid in bids:
        check(type(bid) is int and bid >= 0)
        mask, d = case.cut(path)
        value += bid * d
        for j in np.flatnonzero(mask):
            slack[j] -= bid
    common = min(slack)
    adjusted = value + case.groups * common
    return offset * case.groups + g * ceildiv(adjusted, FACTOR), common


def lower(case, budget=50):
    """Separate rounded cover inequalities. Only integer-checked dual values are reported."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix

    offset, g, cent = case.units
    rows = {}

    def add(key):
        v, d = case.cut(key)
        label = np.packbits(v).tobytes()
        if d and (label not in rows or rows[label][0] < d):
            rows[label] = (d, v, key)
            return True
        return False

    for key in case.seed():
        add(key)
    best = 0
    solved = None
    check(budget >= 1)
    for turn in range(1, budget + 1):
        attempts = turn
        need, cuts, keys = zip(*rows.values(), strict=True)
        a = csr_matrix(-np.asarray(cuts, dtype=np.int8))
        r = linprog(
            cent,
            A_ub=a,
            b_ub=-np.array(need),
            A_eq=np.ones((1, len(cent))),
            b_eq=[case.groups],
            bounds=(0, None),
            method="highs-ds",
        )
        check(r.success)
        bids = [
            (key, int(np.floor(max(0.0, -q) * FACTOR)))
            for q, key in zip(r.ineqlin.marginals, keys, strict=True)
            if q < 0
        ]
        lo, common = certificate(case, bids)
        if lo >= best:
            result = dict(lower=lo, common=common, bids=bids)
            best = lo
        amounts = case.to_board(r.x)
        gaps = list(violate(case.demand, amounts, case.b, 48))
        slack = gaps[0][0]
        if slack <= 1.0e-7:
            if np.abs(r.x - np.rint(r.x)).max() < 1.0e-7:
                counts = np.rint(r.x).astype(np.int64)
                solved = case.assign(counts)
                check(solved is not None and case.charge(solved) <= case.price @ counts)
            break
        count = sum(add(key) for gap, key in gaps if gap > 1.0e-7)
        check(count > 0)
    return dict(
        **result,
        rounds=attempts,
        gap=slack,
        rows=len(rows),
        fractional=int((np.abs(r.x - np.rint(r.x)) > 1.0e-7).sum()),
        lp=offset * case.groups + g * float(r.fun),
        solved=solved,
    )
