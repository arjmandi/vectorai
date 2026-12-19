"""Simultaneous planning of all levels of one menu of dependent statements.

Each level can be re-solved by itself. A bound on the loss from a forced
arrival simultaneously addresses every level and every item.
"""

from dataclasses import dataclass
from heapq import heappop, heappush
from operator import index

import numpy as np

from .claim_sheet import limits


@dataclass
class Layer:
    lock: np.ndarray
    shown: np.ndarray
    value: float
    upper: float
    forced: np.ndarray | None = None

    def allowed(self, z):
        return not np.any((self.shown & (z < 0)) | (~self.shown & (z > 0)))


@dataclass
class Snapshot:
    views: np.ndarray
    value: float
    upper: float
    split: int
    layers: int
    nodes: int
    paths: int
    reuse: int
    screened: int
    checks: int
    remaining: int
    rest: float

    @property
    def gap(self):
        return max(0.0, self.upper - self.value)


def charge(levels):
    return float(sum(level.upper for level in levels))


def conflict(layers, allowed):
    """Return possible binary splits even if the only failure is an excluded arrival."""
    plan = np.stack([g.shown for g in layers])
    bad = plan[:-1] & ~plan[1:]
    if bad.any():
        return np.nonzero(bad)
    times = len(layers) - plan.sum(0)
    sites = np.flatnonzero(~allowed[times, np.arange(len(times))])
    return np.maximum(0, times[sites] - 1), sites


def restrictions(allowed, cost, caps):
    """Projection of an arrival domain, tightened by the cost of mandatory entries."""
    work = allowed.copy()
    # Removing a too-early arrival cannot create a new mandatory deadline.
    if not work.any(0).all():
        return None, None
    forced = ~np.logical_or.accumulate(work[::-1], axis=0)[::-1][1:]
    spare = caps - forced @ cost
    if np.min(spare) < 0:
        return None, None
    over = (cost[None, :] > spare[:, None]) & ~forced
    work[:-1] &= ~np.logical_or.accumulate(over[::-1], axis=0)[::-1]
    if not work.any(0).all():
        return None, None
    possible = np.logical_or.accumulate(work, axis=0)[:-1]
    return work, (forced.astype(np.int32) - (~possible).astype(np.int32))


def offers(layers):
    """All release-time upper bounds for every address, conditional on one arrival."""
    below = np.stack([a.forced[0] for a in layers])
    above = np.stack([a.forced[1] for a in layers])
    m, n = below.shape
    x = np.zeros((m + 1, n))
    x[1:] = below.cumsum(0)
    x[:-1] += above[::-1].cumsum(0)[::-1]
    return x


class Joint:
    """Best-first branch search. All score differences refer to sums over versions."""

    def __init__(self, t, w, caps, *, inner=2049, tol=1.0e-6, probe=True, passes=1, steps=6):
        self.t, self.w = t, t.weight(w)
        self.caps = limits(caps)
        if (
            (np.diff(self.caps) < 0).any()
            or index(inner) < 1
            or index(passes) < 0
            or index(steps) < 0
            or not np.isfinite(tol)
            or tol < 0
        ):
            raise ValueError("Check limits")
        self.inner, self.tol, self.probe = index(inner), float(tol), bool(probe)
        self.passes, self.steps = index(passes), index(steps)
        self.m, self.n = len(self.caps), t.n
        self.top = self.rest = self.best = 0.0
        self.margin = 1.0e-10 * max(1.0, self.m * self.w.sum())
        self.keep = np.zeros((self.m, self.n), bool)
        self.agenda = []
        self.memo = {}
        self.layers = self.nodes = self.paths = self.reuse = 0
        self.checks = self.split = self.seen = self.screened = 0
        self.started = False

    def save(self, plan):
        if (plan[:-1] & ~plan[1:]).any() or (plan @ self.t.cost > self.caps).any():
            raise ArithmeticError("Invalid nested plan")
        value = float(self.t.value(plan, self.w).sum())
        if value > self.best:
            self.best = value
            self.keep = plan.copy()
        return value

    def key(self, k, z):
        return k, z.tobytes()

    def solve(self, k, z, old=None):
        """A feasible parent witness is still valid under a more restrictive lock."""
        if old is not None and old.allowed(z):
            self.reuse += 1
            return old
        code = self.key(k, z)
        if code in self.memo:
            self.reuse += 1
            return self.memo[code]
        layer = self.calculate(k, z)
        self.layers += 1
        self.memo[code] = layer
        return layer

    def calculate(self, k, z):
        fit = self.t.optimize(
            self.w,
            self.caps[k],
            z,
            nodes=self.inner,
            steps=self.steps,
            tol=self.tol,
            per_topic=True,
            screens=1,
        )
        self.paths += fit.paths
        self.nodes += fit.nodes
        return Layer(z.copy(), fit.mask, fit.value, fit.upper)

    def examine(self, k, z, prev):
        """Use a conditional affine relaxation. No work on new locks if the old
        relaxation and its solution remain available."""
        if prev is not None and prev.allowed(z):
            if prev.forced is None:
                # Cache only the parent region. This layer can belong to a sibling.
                prev.forced = self.relax(k, prev.lock, prev.upper)
            return prev.forced
        return self.relax(k, z, prev.upper if prev is not None else np.inf)

    def relax(self, k, z, cut):
        low = self.t.gains(z == 1)
        high = np.maximum(low, np.minimum(self.maximum[:, k], self.t.gains(z != -1)))
        slope = self.t.secant(low, high, self.w)
        base = float(self.t.fractions(low) @ self.w - slope @ low)
        self.checks += 1
        self.paths += 1
        a, _ = self.t.sensitivity(slope, self.caps[k], z)
        return np.minimum(a + base, cut)

    def start(self):
        if self.started:
            raise RuntimeError("Already initialized")
        self.started = True
        raw = np.ones((self.m + 1, self.n), bool)
        allowed, locks = restrictions(raw, self.t.cost, self.caps)
        if self.probe:
            self.maximum, _ = self.t.linear(np.eye(self.t.d), self.caps)
            self.paths += self.t.d
        single = [self.solve(k, z) for k, z in enumerate(locks)]
        self.top = charge(single)
        self.independent = np.stack([a.shown for a in single])
        self.uncoupled = float(sum(a.value for a in single))
        # Defend the broadest level first. Check each other anchor symmetrically.
        self.seeds = []
        for i in reversed(range(self.m)):
            views = self.independent.copy()
            for k in range(i - 1, -1, -1):
                lock = np.where(views[k + 1], locks[k], -1).astype("i")
                views[k] = self.solve(k, lock, single[k]).shown
            for k in range(i + 1, self.m):
                lock = np.where(views[k - 1], 1, locks[k]).astype("i")
                views[k] = self.solve(k, lock, single[k]).shown
            value = self.save(views)
            self.seeds.append((i, value, views.copy()))
        self.submit(allowed, single, self.top)
        return self.snapshot()

    def submit(self, allowed, parent, prior):
        upper = prior
        old = list(parent)
        for turn in range(self.passes + 1):
            allowed, z = restrictions(allowed, self.t.cost, self.caps)
            if allowed is None or upper <= self.best:
                return
            active = self.probe and turn < self.passes
            if active:
                ceilings = []
                for k, layer in enumerate(old):
                    f = self.examine(k, z[k], layer)
                    if layer.allowed(z[k]):
                        layer.forced = f
                    ceilings.append(Layer(z[k], layer.shown, layer.value, layer.upper, f))
                sell = offers(ceilings)
                possible = sell > self.best + self.margin
                bound = np.max(np.where(allowed, sell, -np.inf), axis=0).min()
                upper = min(upper, float(bound))
                if upper <= self.best:
                    return
                oldsize = allowed.sum()
                allowed &= possible
                removed = int(oldsize - allowed.sum())
                if removed:
                    self.rest = max(self.rest, self.best + self.margin)
                    self.screened += removed
                    continue
            break
        # The strongest necessary cuts are often established at the smallest caps.
        costs = np.array([a.upper for a in old])
        for k in range(self.m):
            s = self.solve(k, z[k], old[k])
            old[k] = s
            costs[k] = min(costs[k], s.upper)
            upper = min(upper, float(costs.sum()))
            if upper <= self.best:
                return
        roles, sites = conflict(old, allowed)
        if not len(sites):
            self.save(np.stack([a.shown for a in old]))
            self.rest = max(self.rest, upper)
            return
        if self.probe:
            for k, a in enumerate(old):
                if a.forced is None:
                    # Shared across descendants which inherit this plan.
                    a.forced = self.relax(k, a.lock, a.upper)
            vals = offers(old)
            vals[~allowed] = -np.inf
            upper = min(upper, float(vals.max(0).min()))
            if upper <= self.best:
                return
            merit = np.array(
                [
                    max(vals[: k + 1, i].max(), vals[k + 1 :, i].max())
                    for k, i in zip(roles, sites, strict=True)
                ]
            )
        else:
            merit = np.zeros(len(sites))
        col = np.lexsort((-self.t.cost[sites], merit))[0]
        k, i = int(roles[col]), int(sites[col])
        self.push(allowed, z, old, upper, k, i)

    def push(self, allowed, z, old, upper, k, i):
        if not allowed[: k + 1, i].any() or not allowed[k + 1 :, i].any():
            raise ArithmeticError("Split did not reduce the domain")
        self.seen += 1
        heappush(self.agenda, (-upper, self.seen, k, i, allowed, old))

    def snapshot(self):
        high = max(self.best, self.rest, -self.agenda[0][0] if self.agenda else 0.0)
        return Snapshot(
            self.keep.copy(),
            self.best,
            high,
            self.split,
            self.layers,
            self.nodes,
            self.paths,
            self.reuse,
            self.screened,
            self.checks,
            len(self.agenda),
            self.rest,
        )

    def advance(self, until):
        if not self.started or index(until) < self.split:
            raise ValueError("Check progress")
        while (
            self.agenda
            and self.split < until
            and -self.agenda[0][0] > self.best + self.m * self.tol
        ):
            high, _, k, i, allowed, old = heappop(self.agenda)
            self.split += 1
            for block in (slice(k + 1, None), slice(None, k + 1)):
                child = allowed.copy()
                child[block, i] = False
                self.submit(child, old, -high)
        return self.snapshot()
