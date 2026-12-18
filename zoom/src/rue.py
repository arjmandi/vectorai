"""Optimistic resource floors with independently checkable supporting prices."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from .guten import check

UNIT = 1_000_000
TICKS = 10_000
CAP = 1000
DIM = ("f1", "source", "late", "hard")


@dataclass(frozen=True)
class Problem:
    """Relative utility per action against the actual initial answer, conservatively rounded."""

    gain: np.ndarray
    charge: np.ndarray
    need: np.ndarray

    def verify(self):
        n, k = self.charge.shape
        check(
            n <= 30000
            and n > 0
            and 1 <= k <= 16
            and self.gain.shape == (n, k, 4)
            and self.need.shape == (4,)
        )
        for a in (self.gain, self.charge, self.need):
            check(a.dtype == np.dtype("i8"))
        check(
            np.max(abs(self.gain)) <= UNIT and self.charge.min() >= 1 and self.charge.max() <= 512
        )
        check(np.max(abs(self.need)) <= 2 * n * UNIT)
        return self


def make(d, tol, price, menu):
    check(tol in (0, 1) and price in ("calls", "positions") and menu in ("eight", "perfect"))
    f = d["f1"]
    z = d["source"]
    n = len(f)
    check(f.shape == z.shape == (n, 10) and np.isfinite(f).all() and f.min() >= 0 and f.max() <= 1)
    check(np.isin(z, (0, 1)).all())
    # Last column is the eight-read reference. Columns 1..8 are its individual reads.
    cap = np.minimum(UNIT, np.ceil(f * UNIT).astype("i8") + 1)
    cap[:, -1] = np.maximum(0, np.floor(f[:, -1] * UNIT).astype("i8") - 1)
    active = np.column_stack([np.ones((n, 2), "i8"), d["late"], d["hard"]]).astype("i8")
    check(active.sum(0).min() > 0 and np.isin(active, (0, 1)).all())
    values = np.stack([cap, z.astype("i8") * UNIT, cap, cap], axis=2) * active[:, None, :]
    proposal = values[:, 0, :]
    need = (values[:, -1] - proposal).sum(0) - (UNIT // 100) * tol * active.sum(0)
    cost = d["cost"].astype("i8")
    if price == "calls":
        cost = np.ones_like(cost)
    options = values[:, 1:-1]
    if menu == "perfect":
        options = (active * UNIT)[:, None, :]
        cost = cost.min(1, keepdims=True)
    return Problem(options - proposal[:, None, :], cost, need).verify()


def hull(cost, benefit):
    """Undominated upper edges in order of decreasing benefit per cost."""
    envelope = [(0, 0)]
    for x, y in sorted(
        [(int(c), int(b)) for c, b in zip(cost, benefit, strict=True)], key=lambda p: (p[0], -p[1])
    ):
        u, v = envelope[-1]
        if x == u or y <= v:
            continue
        while len(envelope) > 1:
            a, b = envelope[-2]
            if (v - b) * (x - u) > (y - v) * (u - a):
                break
            envelope.pop()
            u, v = a, b
        envelope.append((x, y))
    return [(x - u, y - v) for (u, v), (x, y) in zip(envelope, envelope[1:], strict=False)]


def cheapest(p, k):
    n = int(p.need[k])
    if n <= 0:
        return Fraction(0)
    edges = []
    for c, u in zip(p.charge, p.gain[:, :, k], strict=True):
        edges.extend(hull(c, u))
    cost = 0
    for x, y in sorted(edges, key=lambda t: Fraction(t[0], t[1])):
        if n <= y:
            return Fraction(cost) + Fraction(x * n, y)
        n -= y
        cost += x
    raise ValueError("Individual quality target impossible")


def certificate(p, ticks):
    t = np.asarray(ticks, dtype="i8")
    check(t.shape == (4,) and np.all((0 <= t) & (t <= CAP * TICKS)))
    # With n<=30000, 4 dimensions and prices <= CAP, all per-action products
    # and their sums fit in signed 64 bits. Use Python integers for the last step.
    bonus = (p.gain @ t - p.charge * (UNIT * TICKS)).max(1).clip(min=0)
    total = sum(int(x) * int(y) for x, y in zip(p.need, t, strict=True)) - int(bonus.sum())
    return Fraction(total, UNIT * TICKS)


def joint(p, iterations=96):
    """Kelley cuts to find useful prices. Only integer certificates affect the floor."""
    n = len(p.charge)
    a = p.gain.astype("d") / UNIT
    d = p.need.astype("d") / UNIT
    prices = np.zeros(4)
    best = Fraction(0)
    pick = np.zeros(4, "i8")
    cuts = []
    costs = []
    rx = np.arange(n)
    upper = float(p.charge.max(axis=1).sum())
    for _ in range(iterations):
        ticks = np.rint(prices.clip(0, CAP) * TICKS).astype("i8")
        value = certificate(p, ticks)
        if value > best:
            pick = ticks
            best = value
        net = a @ prices - p.charge
        j = np.argmax(net, axis=1)
        use = net[rx, j] > 0
        gradient = d - a[rx[use], j[use]].sum(0)
        cost = int(p.charge[rx[use], j[use]].sum())
        cuts.append([*(-gradient / n), 1])
        costs.append(cost / n)
        ans = linprog(
            [0, 0, 0, 0, -1],
            A_ub=cuts,
            b_ub=costs,
            bounds=[(0, CAP)] * 4 + [(None, None)],
            method="highs",
            options={"dual_feasibility_tolerance": 1e-9, "primal_feasibility_tolerance": 1e-9},
        )
        check(ans.success)
        lower = gradient @ prices + cost
        prices = ans.x[:4]
        upper = ans.x[-1] * n
        # The finite price box only limits the search. No upper bound on the primal
        # is claimed from an unfinished or boxed dual solve.
        if upper - lower <= max(0.0001, n * 1e-8):
            break
    check(certificate(p, pick) == best)
    return best, pick, len(cuts), upper


def ceil(q):
    return -(-q.numerator // q.denominator)


def solve(p):
    singles = [cheapest(p, k) for k in range(4)]
    bound, ticks, steps, box = joint(p)
    floor = max(*singles, bound)
    return dict(
        **{v: float(b) for b, v in zip(singles, DIM, strict=True)},
        **{"price_" + v: int(x) for v, x in zip(DIM, ticks, strict=True)},
        steps=steps,
        boxed_estimate=box,
        certificate=float(bound),
        numerator=floor.numerator,
        denominator=floor.denominator,
        fractional=float(floor),
        necessary=ceil(floor),
    )
