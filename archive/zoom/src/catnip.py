"""Exact path enumeration, changes of evidence and gradients on sets of changed pairs."""

from dataclasses import dataclass

import numpy as np

from .guten import check

SIZES = (48, 112)
KINDS = ("end", "pair", "joint")
TARGETS = ("label", "all")
PENALTIES = (0.0002, 0.002)


def maxima(lengths, cap, active):
    """Enumerate all inclusion-maximal subsets, sorted by earliest inclusion."""
    out = []
    n = len(lengths)

    def visit(i, remaining, smallest, have):
        if i == n:
            if remaining < smallest:
                out.append(have)
            return
        if not active >> i & 1:
            return visit(i + 1, remaining, smallest, have)
        if lengths[i] <= remaining:
            visit(i + 1, remaining - lengths[i], smallest, have | (1 << i))
        visit(i + 1, remaining, min(smallest, lengths[i]), have)

    visit(0, cap, cap + 1, 0)
    return out


def catalog(cost, limits=SIZES):
    """Ties prefer the earlier short view, then the earlier second view."""
    a, b = limits
    n = len(cost)
    check(0 <= a <= b and 0 < n <= 16 and all(t > 0 for t in cost))
    whole = (1 << n) - 1
    short = maxima(cost, a, whole)
    wider = maxima(cost, b, whole)
    paths = [(x, y) for y in wider for x in maxima(cost, a, y)]

    def key(pair):
        return tuple(-int(f"{k:0{n}b}"[::-1], 2) for k in pair)

    paths.sort(key=key)
    return np.array(paths, dtype="i"), (np.array(short, "i"), np.array(wider, "i"))


def incidence(mask, n):
    return ((np.asarray(mask)[..., None] >> np.arange(n)) & 1).astype("i")


def masks(code, events, n):
    """Project a sentence subset onto the union of its observed contrast bits."""
    u = np.zeros(1 << n, "i")
    for j, m in enumerate(events):
        q = 1 << j
        u[q : q * 2] = u[:q] | int(m)
    return u[code]


def zeta(x, back=False):
    """Rowwise subset sums or their transpose. No subtraction."""
    a = x.copy()
    size = 1
    while size < a.shape[-1]:
        h = a.reshape(-1, 2, size)
        if back:
            h[:, 0, :] += h[:, 1, :]
        else:
            h[:, 1, :] += h[:, 0, :]
        size *= 2
    return a


def factors(target, kind, bits):
    """Inclusion-exclusion signs or singleton weights for the same graph."""
    subsets = np.arange(1 << bits)
    counts = np.array([i.bit_count() for i in range(len(subsets))])
    subset = (target[:, None] & subsets) == subsets
    if kind == "joint":
        return np.where(subset, 1 - 2 * (counts % 2), 0).astype("d")
    check(kind in ("pair", "end"))
    coef = -(subset & (counts == 1)).astype("d")
    coef /= np.maximum(1, counts[target])[:, None]
    return coef


def expected(table, coef, kind, members):
    """One expectation per independent group, and derivative of their sum.

    Each row of table is a distribution over covered edge sets for a single
    version. Absent versions, if present, must put all mass on the empty set.
    The two endpoints of any edge are its only possible witnesses.
    """
    g, m = members.shape
    u = table.shape[-1]
    check(table.shape == (g * m, u) and coef.shape == (g, u))
    avoid = zeta(table)[members, ::-1]
    if kind == "end":
        # Nonincident endpoints avoid any singleton with probability one.
        # Subtract their constant; divide by the two actual endpoints.
        value = 1 + ((avoid.sum(axis=1) - (m - 2)) * coef).sum(-1) / 2
        derivative = np.broadcast_to(coef[:, None, :] / 2, (g, m, u))
    else:
        prefix = np.ones((g, m + 1, u))
        suffix = np.ones((g, m + 1, u))
        np.cumprod(avoid, axis=1, out=prefix[:, 1:])
        np.cumprod(avoid[:, ::-1], axis=1, out=suffix[:, :-1][:, ::-1])
        value = (prefix[:, -1] * coef).sum(-1) + int(kind == "pair")
        derivative = prefix[:, :-1] * suffix[:, 1:] * coef[:, None]
    check(np.min(value) > -2e-10 and np.max(value) < 1 + 2e-10)
    incoming = np.empty_like(table)
    incoming[members] = derivative[:, :, ::-1]
    return value, zeta(incoming, True)


@dataclass
class Flow:
    ptr: np.ndarray
    seen: np.ndarray
    members: np.ndarray
    target: np.ndarray
    bits: int = 6

    def prepare(self):
        n = len(self.ptr) - 1
        check(np.all(np.diff(self.ptr) > 0) and self.ptr[0] == 0)
        check(np.array_equal(np.sort(self.members.ravel()), np.arange(n)))
        check(self.seen.shape == (self.ptr[-1], 2))
        check(self.target.shape == (len(self.members),))
        u = 1 << self.bits
        check(self.seen.min() >= 0 and self.seen.max() < u)
        check(self.target.min() >= 0 and self.target.max() < u)
        self.owner = np.repeat(np.arange(n, dtype="i"), np.diff(self.ptr))
        self.bin = np.ascontiguousarray((self.owner[:, None] * u + self.seen).T, dtype=np.intp)
        self.spaces = n * u
        self.u = u
        return self

    def reward(self, scores, kind, goal="label"):
        n = len(self.ptr) - 1
        target = self.target if goal == "label" else np.full_like(self.target, self.u - 1)
        coef = factors(target, kind, self.bits)
        maxima = np.maximum.reduceat(scores, self.ptr[:-1])
        weight = np.exp(scores - maxima[self.owner])
        norm = np.add.reduceat(weight, self.ptr[:-1])
        p = weight / norm[self.owner]
        cost = np.zeros(len(self.members))
        delta = np.zeros(len(scores))
        for cells in self.bin:
            raw = np.bincount(cells, p, minlength=self.spaces).reshape(n, self.u)
            value, dv = expected(raw, coef, kind, self.members)
            cost += value
            delta += dv.ravel()[cells]
        center = np.add.reduceat(delta * p, self.ptr[:-1])
        scale = 2 * len(cost)
        return float(cost.sum() / scale), (delta - center[self.owner]) * p / scale


def loss(beta, path, flow, kind, goal, ridge):
    val, d = flow.reward(path @ beta, kind, goal)
    return -val + ridge * (beta @ beta) / 2, ridge * beta - d @ path
