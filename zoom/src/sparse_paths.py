"""Exact path of displayed words for every purchase count. See THEORY §§816–817."""

from dataclasses import dataclass

import numpy as np

from .guten import WIDTHS, check, nested
from .guten_inspect import full
from .guten_windows import exact


def cliques(left, right, size, width):
    """Maximal sets of cores simultaneously touched by the widest display."""
    a = exact(left, "i8")
    b = exact(right, "i8")
    check(a.ndim == 1 and a.shape == b.shape and len(a) > 0)
    check(0 < width <= size and ((0 <= a) & (a < b) & (b <= size)).all())
    start = np.maximum(0, a - width + 1)
    stop = np.minimum(size - width, b - 1)
    check((start <= stop).all())
    # Every active set is contained in the set at its smallest right endpoint.
    alive = (start <= stop[:, None]) & (stop[:, None] <= stop)
    masks = {tuple(np.flatnonzero(row).tolist()) for row in alive}
    sets = []
    for group in sorted(masks, key=lambda v: (-len(v), v)):
        g = set(group)
        if not any(g <= v for v in sets):
            sets.append(g)
            yield group


@dataclass(frozen=True)
class Event:
    start: int
    stop: int
    items: tuple
    cap: int


def events(groups, order, bills, levels):
    k = len(order)
    phase = 1 + np.argsort(order)
    for group in groups:
        changes = [0, *sorted(int(phase[j]) for j in group), k + 1]
        for lo, hi in zip(changes[:-1], changes[1:], strict=True):
            items = tuple((j, int(phase[j] <= lo)) for j in group)
            yield Event(lo, hi, items, levels * sum(int(bills[j, t]) for j, t in items))


class Path:
    """The offline solver may share a local calculation only while its inputs are unchanged."""

    def __init__(self, left, right, size, order, bill, widths=WIDTHS):
        self.size = int(size)
        self.widths = exact(widths, "i4")
        self.left = exact(left, "i4")
        self.right = exact(right, "i4")
        self.k = len(self.left)
        self.order = exact(order, "i4")
        self.bill = exact(bill, "i8")
        check(
            1 <= self.k <= 256
            and self.order.shape == (self.k,)
            and np.array_equal(np.sort(self.order), np.arange(self.k))
        )
        check(
            self.widths.ndim == 1
            and len(self.widths) > 0
            and (self.widths > 0).all()
            and (np.diff(self.widths) > 0).all()
        )
        check(
            self.bill.shape == (self.k, 2)
            and (self.bill >= 0).all()
            and self.bill.max(1).astype("d").sum() <= 2**52
        )
        self.groups = tuple(cliques(self.left, self.right, self.size, int(self.widths[-1])))
        self.table = tuple(events(self.groups, self.order, self.bill, len(self.widths)))
        self.limit = np.full((len(self.table), self.k + 1), -1, "i8")
        for i, event in enumerate(self.table):
            self.limit[i, event.start : event.stop] = event.cap
        self.best = np.full(self.k + 1, -1, "i8")
        self.x = np.zeros((self.k + 1, len(self.widths)), "i4")
        self.gain = np.zeros_like(self.x, "i8")
        self.known = {}
        self.solved = 0
        self.pending = []

    def request(self):
        check(not self.pending)
        # Equality cannot be ignored. An unresolved tie might start earlier.
        high = self.limit.max(0)
        cols = np.flatnonzero(high >= self.best)
        if not len(cols):
            check((self.best >= 0).all())
            return ()
        chosen = self.limit.argmax(0)[cols]
        check((high[cols] >= 0).all())
        self.pending = np.unique(chosen).tolist()
        required = {t for j in self.pending for t in self.table[j].items}
        return tuple(sorted(required - self.known.keys()))

    def fill(self, details):
        check(self.pending)
        required = {v for i in self.pending for v in self.table[i].items}
        check(set(details) == required - self.known.keys())
        for (j, t), terms in details.items():
            terms.audit(int(self.left[j]), int(self.right[j]), int(self.bill[j, t]), self.size)
        self.known.update(details)
        for i in self.pending:
            event = self.table[i]
            z = full(tuple(self.known[t] for t in event.items), self.size, self.widths)
            value = z.total
            check(0 <= value <= event.cap)
            for col in range(event.start, event.stop):
                if value > self.best[col] or (
                    value == self.best[col] and tuple(z.x[::-1]) < tuple(self.x[col, ::-1])
                ):
                    self.best[col] = value
                    self.x[col] = z.x
                    self.gain[col] = z.gain
            self.limit[i, :] = -1
        self.solved += len(self.pending)
        self.pending = []

    def solution(self):
        check(not self.pending and (self.best > self.limit.max(0)).all() and (self.best >= 0).all())
        check(
            np.array_equal(self.gain.sum(1), self.best)
            and nested(self.x, self.size, self.widths).all()
        )
        return self.x, self.gain


def run(paths, ask):
    """Collect all newly needed detailed forecasts in one batch per wave."""
    waves = 0
    check(len(paths) > 0)
    while True:
        jobs = []
        for i, p in enumerate(paths):
            jobs.extend((i, j, t) for j, t in p.request())
        if not any(p.pending for p in paths):
            break
        waves += 1
        links = [{} for _ in paths]
        if jobs:
            q, j, t = np.asarray(jobs, "i4").T
            fee = np.array([paths[i].bill[u, v] for i, u, v in jobs], "i8")
            for (i, u, v), terms in zip(jobs, ask(q, j, t, fee), strict=True):
                links[i][u, v] = terms
        for p, r in zip(paths, links, strict=True):
            if p.pending:
                p.fill(r)
            else:
                check(not r)
    x, gain = map(np.stack, zip(*(p.solution() for p in paths), strict=True))
    return (
        x,
        gain,
        dict(
            groups=sum(len(p.groups) for p in paths),
            events=sum(len(p.table) for p in paths),
            solved=sum(p.solved for p in paths),
            expanded=sum(len(p.known) for p in paths),
            paid=sum(sum(t for _, t in p.known) for p in paths),
            waves=waves,
        ),
    )
