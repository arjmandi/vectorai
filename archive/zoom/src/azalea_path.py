"""Exact coupled capacity optimization by branching only on a witnessed violation."""

from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np

from .bind import Line, build
from .bind_cap import Layout
from .guten import WIDTHS, check


@dataclass
class Proposal:
    mask: np.ndarray
    gain: np.ndarray

    @property
    def value(self):
        return int(self.gain.sum())

    def monotone(self):
        return not np.any(self.mask[:-1] & ~self.mask[1:])


@dataclass
class Certificate:
    choices: dict
    lower: int
    upper: int
    expanded: int
    calls: int
    left: int
    states: int


def grid(n, spans, costs):
    line = Line.make([n], 0)
    field = build(line, spans, costs)
    return Layout.from_field(field, spans, costs)


def couple(layout, caps=WIDTHS, limit=32, *, direct=False, required=None, allowed=None):
    """Three independent maximum closures give an upper bound at every node."""
    cap = np.asarray(caps, "i8")
    n = len(layout.cells)
    check(cap.shape == (3,) and cap[0] >= 0 and (np.diff(cap) > 0).all() and limit >= 0)
    zero = np.zeros((3, n), bool)
    low = zero.copy() if required is None else np.asarray(required, bool).copy()
    high = ~zero if allowed is None else np.asarray(allowed, bool).copy()
    check(low.shape == high.shape == zero.shape)
    low = np.logical_or.accumulate(low, axis=0)
    high = np.logical_and.accumulate(high[::-1], axis=0)[::-1]
    check(not (low & ~high).any() and np.all(low @ layout.length <= cap))
    calls = states = 0

    def one(j, lo, hi):
        nonlocal calls, states
        a = layout.solve([cap[j]], required=lo, allowed=hi, direct=direct)
        calls += 1
        states += a.states
        return a.take[0], a.gain[0]

    if required is None and allowed is None:
        x = layout.solve(cap, direct=direct)
        calls += 1
        states += x.states
        free = Proposal(x.take, x.gain)
    else:
        free = Proposal(zero.copy(), np.zeros(3, "i8"))
        for j in range(3):
            free.mask[j], free.gain[j] = one(j, low[j], high[j])
    bank = {"independent": free}

    def commit(order):
        take = free.mask.copy()
        gain = free.gain.copy()
        lo = low.copy()
        hi = high.copy()
        for j in order:
            invalid = (take[j] & ~hi[j]) | (lo[j] & ~take[j])
            if invalid.any():
                take[j], gain[j] = one(j, lo[j], hi[j])
            lo[j:] |= take[j]
            hi[: j + 1] &= take[j]
            # An arbitrary future requirement can consume more than the slack
            # left by an earlier greedy choice. The decreasing order is safe.
            if required is not None and (lo @ layout.length > cap).any():
                return bank["backward"]
        p = Proposal(take, gain)
        check(p.monotone() and p.value <= free.value)
        return p

    bank["backward"] = commit((2, 1, 0))
    bank["forward"] = commit((0, 1, 2))
    bank["middle"] = commit((1, 0, 2))
    best = max((bank[k] for k in ("middle", "backward", "forward")), key=lambda p: p.value)
    heap = []
    count = 0

    def consider(p, lo, hi):
        nonlocal count, best
        if p.value <= best.value:
            return
        if p.monotone():
            best = p
        else:
            count += 1
            heappush(heap, (-p.value, count, p, lo, hi))

    consider(free, low, high)
    expanded = 0
    while heap and expanded < limit and -heap[0][0] > best.value:
        _, _, p, lo, hi = heappop(heap)
        cut = p.mask[:-1] & ~p.mask[1:]
        # Use the longest conflicting cell first. Ties use earlier level and address.
        level, i = np.unravel_index((cut * layout.length).argmax(), cut.shape)
        check(cut[level, i] and hi[level, i] and not lo[level, i])
        expanded += 1
        for enter in (True, False):
            a = lo.copy()
            b = hi.copy()
            if enter:
                a[level:, i] = True
            else:
                b[: level + 1, i] = False
            if (a & ~b).any() or np.any(a @ layout.length > cap):
                continue
            q = Proposal(p.mask.copy(), p.gain.copy())
            for j in np.flatnonzero(((q.mask & ~b) | (a & ~q.mask)).any(1)):
                q.mask[j], q.gain[j] = one(j, a[j], b[j])
                if q.value <= best.value:
                    break
            else:
                check(q.value <= p.value)
                consider(q, a, b)
    upper = max(best.value, -heap[0][0] if heap else 0)
    bank["coupled"] = best
    check(best.monotone() and best.value <= upper <= free.value)
    for k, p in bank.items():
        check(
            (p.mask @ layout.length <= cap).all()
            and not (p.mask & ~high).any()
            and not (low & ~p.mask).any()
        )
        check(k == "independent" or p.monotone())
    return Certificate(bank, best.value, upper, expanded, calls, len(heap), states)
