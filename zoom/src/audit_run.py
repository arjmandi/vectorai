"""Causal protocols. Forecast routines receive only explicitly purchased responses."""

from dataclasses import dataclass

import numpy as np

from .audit_order import needed, overlaps, pack
from .audit_policy import steps, strength, trace
from .finite_audit import prefix


@dataclass
class Outcome:
    mask: np.ndarray
    paid: np.ndarray
    choice: np.ndarray
    waves: list
    threshold: int | tuple


class Reader:
    def __init__(self, a, buy):
        self.a = a
        self.buy = buy
        self.n, self.m = a["prior"].shape
        self.mask = np.zeros((self.n, self.m), bool)
        self.paid = np.zeros((self.n, self.m, 5), "f")
        self.waves = []

    def request(self, i, j):
        if len(i):
            if self.mask[i, j].any() or len(set((i * self.m + j).tolist())) != len(i):
                raise ValueError("Repeated read")
            x = self.buy(i, j)
            if x.shape != (len(i), 5) or x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError("Check answer format")
            self.paid[i, j] = x
            self.mask[i, j] = True
            self.waves.append(len(i))
        return self.paid[i, j]

    def rows(self, which):
        use = np.flatnonzero(which)

        def read(i, j):
            idx = use[i]
            return self.request(idx, j)

        return read

    def apply(self, target):
        self.request(*np.nonzero(target & ~self.mask))

    def scores(self):
        return strength(self.a["prior"], self.paid)

    def report(self, cut):
        if not self.mask.any(1).all() or self.mask.sum() != sum(self.waves):
            raise ArithmeticError("Missing or repeated charge")
        winner = np.where(self.mask, self.scores(), -np.inf).argmax(1)
        return Outcome(self.mask, self.paid, winner, self.waves, cut)


def panels(a, pick):
    keys = ("prior", "head", "lengths", "question", "lead", "initial", "last", "starts", "ends")
    return {k: a[k][pick] for k in keys}


def paths(a, y, arc):
    if arc:
        return overlaps(y, 2 * a["head"][:, :, 2])
    ix = np.argsort(np.argsort(-y, axis=1, kind="stable"), axis=1, kind="stable")
    before = ix[:, None, :] < ix[:, :, None]
    return np.packbits(before, axis=2, bitorder="little")


def sample(rule, rng):
    mask = np.zeros(rule.n, bool)
    mask[rng.choice(rule.n, rule.audit, replace=False)] = True
    return mask


def limited(a, rule, k):
    n, m = a["prior"].shape
    if rule.n != n or not 1 <= k < m or n < 1:
        raise ValueError("Incorrect question audit contract")


def rows(a, buy, rule, rng, k, arc, first, ranking, same=False):
    """Two waves. Choose the offer independently of the survey, using only the opener."""
    limited(a, rule, k)
    r = Reader(a, buy)
    inspected = sample(rule, rng)
    mask = np.broadcast_to(inspected[:, None], r.mask.shape).copy()
    i = np.arange(r.n)
    mask[i, first] = True
    r.apply(mask)
    order, value = ranking(a, r.paid[i, first].copy())
    if not np.array_equal(order[:, 0], first):
        raise ValueError("Wrong opener")
    step = steps(order, value, k, same)
    live = panels(a, inspected)
    joint = needed(paths(live, r.scores()[inspected], arc), k)
    last = np.where(joint, step[inspected], 0).max(1)
    cut = prefix(last, rule.allowed)
    r.apply(step <= cut)
    return r.report(cut)


def feedback(a, buy, rule, rng, k, arc, model=None, gamma=None, same=False):
    """Replay full trajectories only on the audit. Stop all other rows at the calibrated offer."""
    limited(a, rule, k)
    r = Reader(a, buy)
    inspected = sample(rule, rng)
    r.apply(inspected[:, None] & np.ones_like(r.mask))
    loc = np.flatnonzero(inspected)
    if inspected.all():
        return r.report(0)
    live = panels(a, inspected)
    audit = trace(live, lambda i, j: r.paid[loc[i], j], model, gamma, k)
    joint = needed(paths(live, r.scores()[inspected], arc), k)
    ordered = np.take_along_axis(joint, audit.order, 1)
    h = np.where(ordered, np.arange(r.m), -1).max(1)
    if same:
        size = max(k, prefix((h + 1).astype(int), rule.allowed))
        cut = None
    else:
        # Sort from least urgent to most urgent. A larger tie key is later.
        ends = [(float(audit.offer[i, t]), int(loc[i]), int(t)) for i, t in enumerate(h) if t >= k]
        ends.sort(key=lambda z: (z[0], -z[1], -z[2]))
        cut = ends[rule.allowed] if len(ends) > rule.allowed else (np.inf, -1, -1)
    other = panels(a, ~inspected)
    if same:
        # A depth cutoff needs no hidden scores beyond that depth.
        def limited_read(i, j):
            return r.rows(~inspected)(i, j)

        short = trace(
            other,
            limited_read,
            model,
            gamma,
            size if size < r.m else k,
            (np.inf, -1, -1) if size < r.m else None,
        )
        assert np.all(short.paid.sum(1) == size)
        return r.report(size - k)
    trace(other, r.rows(~inspected), model, gamma, k, cut=cut, rows=np.flatnonzero(~inspected))
    return r.report(cut)


def blockers(a, y, active, inspect, k, arc):
    """Ignore all unpaid comparisons even if placeholders introduce extra crossing times."""
    rows = np.flatnonzero((inspect & ~active).any(1))
    needs = np.zeros_like(active, "i")
    if len(rows):
        p = paths(panels(a, rows), y[rows], arc)
        # Change uint8 to signed integers before subtracting depth.
        count = np.bitwise_count(p & pack(active[rows])[:, None, None]).min(2).astype("i")
        needs[rows] = np.where(inspect[rows] & ~active[rows], np.maximum(0, k - count), 0)
    return needs


def pairs(a, buy, rule, rng, k, arc, first, ranking, mode="wait", same=False):
    """Pair audits. The schedule remains independent of all sampled responses."""
    r = Reader(a, buy)
    if (
        rule.n != r.n * (r.m - k)
        or not 1 <= k < r.m
        or mode not in ("wait", "opening", "shortfall")
    ):
        raise ValueError("Invalid pair contract")
    i = np.arange(r.n)
    reply = r.request(i, first)
    order, value = ranking(a, reply.copy())
    if not np.array_equal(order[:, 0], first):
        raise ValueError("Wrong opener")
    step = steps(order, value, k, same)
    selected = np.zeros_like(step, bool)
    selected[step > 0] = sample(rule, rng)
    active = step == 0
    r.apply(active | selected)
    when = np.sort(step, axis=1)
    cut = 0
    for _ in range((rule.allowed + 1) * (r.m - k) + 1):
        need = blockers(a, r.scores(), active, selected, k, arc)
        row, col = np.nonzero(need)
        if len(row) <= rule.allowed:
            break
        if mode == "opening":
            earliest = step[row, col]
        else:
            amount = need[row, col] if mode == "shortfall" else 1
            index = np.minimum(r.m - 1, active[row].sum(1) + amount - 1)
            earliest = np.minimum(step[row, col], when[row, index])
        late = prefix(earliest, rule.allowed)
        if late <= cut:
            raise ArithmeticError("No progress")
        cut = late
        active = step <= cut
        r.apply(active)
        if mode == "opening":
            break
    else:
        raise ArithmeticError("Unbounded number of waves")
    return r.report(cut)
