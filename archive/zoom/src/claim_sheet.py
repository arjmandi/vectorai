"""A common reading plan for a menu of questions. No independence across answers."""

import heapq
from dataclasses import dataclass
from operator import index

import numpy as np

from .native import extension


@dataclass
class Result:
    mask: np.ndarray
    value: float
    upper: float
    nodes: int
    paths: int
    steps: int
    root: float
    linear: float
    improved: float
    exclusions: int = 0
    screens: int = 0

    @property
    def gap(self):
        return max(0.0, self.upper - self.value)


def limits(caps):
    b = np.atleast_1d(caps)
    if b.ndim != 1 or not len(b) or b.dtype.kind not in "iu" or b.min() < 0 or b.max() > 2**31 - 1:
        raise ValueError("Check integral word limits")
    return b.astype("i")


class Topics:
    """The last hidden address determines all future transition laws at once."""

    def __init__(self, p, q, cost):
        x, y = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
        self.cost = np.asarray(cost).copy()
        if (
            x.ndim != 2
            or x.shape != y.shape
            or self.cost.shape != (len(x),)
            or self.cost.dtype.kind not in "iu"
            or np.any(self.cost > 2**31 - 1)
        ):
            raise ValueError("Check observations")
        self.cost = self.cost.astype(np.int64)
        self.n, self.d = x.shape
        self.board = extension("claim_sheet").Board(x, y, self.cost)
        self.full = self.gains(np.ones(self.n, bool))
        self.mass = -np.expm1(-self.full)
        self.none = np.zeros(self.n, np.int32)
        self.cost.setflags(write=False)
        self.none.setflags(write=False)

    def lock(self, rules):
        if rules is None:
            return self.none
        z = np.asarray(rules)
        if z.shape != (self.n,) or z.dtype.kind not in "iu" or np.any(z > 1) or np.any(z < -1):
            raise ValueError("Each address requires a ternary lock")
        return z.astype("i")

    def gains(self, shown):
        x = np.asarray(shown)
        if x.ndim < 1 or x.shape[-1] != self.n or x.dtype.kind != "b":
            raise ValueError("Boolean display required")
        g = self.board.evaluate(x.reshape(-1, self.n))
        return g.reshape(*x.shape[:-1], self.d)

    def fractions(self, g):
        t = np.clip(g, 0.0, self.full)
        return np.exp(t - self.full) * (-np.expm1(-t)) / np.where(self.mass > 0, self.mass, 1.0)

    def weight(self, w):
        t = np.asarray(w, float)
        if t.shape != (self.d,) or not np.isfinite(t).all() or t.min() < 0 or t.max() > 1.0e12:
            raise ValueError("Nonnegative finite topic values required")
        return t

    def gradient(self, g, w):
        return (
            np.asarray(w)
            * np.exp(np.clip(np.asarray(g) - self.full, -np.inf, 0.0))
            / np.where(self.mass > 0, self.mass, 1.0)
        )

    def value(self, shown, w):
        return self.fractions(self.gains(shown)) @ self.weight(w)

    def linear(self, weight, caps, lock=None, price=0.0):
        """Independent scalar path optima for all coefficient rows and all budgets."""
        g = np.asarray(weight, dtype=float)
        if g.ndim not in (1, 2) or g.shape[-1] != self.d:
            raise ValueError("Wrong number of topics")
        opt, paths = self.board.solve(np.atleast_2d(g), self.lock(lock), limits(caps), price)
        return (opt[0], paths[0]) if g.ndim == 1 else (opt, paths)

    def secant(self, low, high, w):
        delta = high - low
        # The slope of the chord is f'(high) times (1-exp(-delta))/delta.
        ratio = -np.expm1(-delta) / np.where(delta > 0, delta, 1.0)
        return self.gradient(high, w) * np.where(delta > 0, ratio, 1.0)

    def tighten(self, lock, cap):
        spare = cap - self.cost[lock == 1].sum()
        if spare < 0:
            raise ValueError("Mandatory spans exceed allowance")
        return np.where((lock == 0) & (self.cost > spare), -1, lock).astype("i")

    def split(self, z, w, lo, hi, g):
        """Focus on the parts of the largest attainable secant gap."""
        idx = np.flatnonzero(z == 0)
        n = len(idx)
        lower = np.tile(z == 1, (n, 1))
        upper = np.tile(z != -1, (n, 1))
        lower[np.arange(n), idx] = True
        upper[np.arange(n), idx] = False
        up = np.maximum(self.gains(lower) - lo, 0.0)
        down = np.maximum(hi - self.gains(upper), 0.0)
        a = self.secant(lo, hi, w)
        gap = np.maximum(0.0, (g - lo) * a + w * (self.fractions(lo) - self.fractions(g)))
        uncertainty = np.divide(gap, hi - lo, out=np.zeros_like(gap), where=hi > lo)
        scores = (up + down + np.minimum(up, down)) @ uncertainty
        return idx[np.argmax(scores)]

    def sensitivity(self, weights, cap, lock=None):
        if isinstance(cap, (bool, np.bool_)) or len(limits(cap)) != 1:
            raise ValueError("Check budget")
        return self.board.sensitivity(weights, self.lock(lock), index(cap))

    def optimize(
        self, w, cap, lock=None, *, nodes=1, steps=6, tol=1.0e-9, per_topic=False, screens=0
    ):
        """Maximize expected signed completions. A finite node budget returns a residual."""
        if (
            isinstance(cap, (bool, np.bool_))
            or len(limits(cap)) != 1
            or index(nodes) < 1
            or index(steps) < 0
            or index(screens) < 0
            or not np.isfinite(tol)
            or tol < 0.0
        ):
            raise ValueError("Check search parameters")
        cap = index(cap)
        w = self.weight(w)
        root = self.tighten(self.lock(lock), cap)
        best = root == 1
        value = float(self.value(best, w))
        active = []
        work = paths = turns = 0
        excluded = passes = 0
        linear = improved = top = -np.inf
        maximum = self.full
        if per_topic:
            peak, _ = self.linear(np.eye(self.d), cap, root)
            maximum = np.minimum(maximum, peak[:, 0])
            paths += self.d

        def admit(trial):
            nonlocal value, best
            v = self.gains(trial)
            score = float(self.fractions(v) @ w)
            if score > value:
                value = score
                best = trial.copy()
            return v, score

        def visit(state, prev):
            nonlocal work, paths, turns, top, linear, improved, excluded, passes
            z = self.tighten(state, cap)
            work += 1
            limit = prev
            for turn in range(screens + 1):
                floor = self.gains(z == 1)
                upper = np.maximum(floor, np.minimum(maximum, self.gains(z != -1)))
                slope = self.secant(floor, upper, w)
                intercept = float(self.fractions(floor) @ w - slope @ floor)
                ceilings = None
                if turn < screens:
                    raw, first = self.sensitivity(slope, cap, z)
                    ceilings = raw + intercept
                    limit = min(limit, float(ceilings.max()))
                    passes += 1
                else:
                    a, plan = self.linear(slope, cap, z)
                    first = plan[0]
                    limit = min(limit, intercept + float(a[0]))
                paths += 1
                g, score = admit(first)
                v = score
                if limit + 2.0e-8 * max(1.0, w.sum()) < score:
                    raise ArithmeticError("Inconsistent local bound")
                limit = max(score, limit)
                cur = g
                for _ in range(steps):
                    if limit <= value + tol:
                        break
                    t = self.gradient(cur, w)
                    _, candidate = self.linear(t, cap, z)
                    turns += 1
                    paths += 1
                    cur, new = admit(candidate[0])
                    if new <= v + 1.0e-13:
                        break
                    v = new
                if work == 1 and not turn:
                    top = limit
                    linear = score
                    improved = v
                if limit <= value or ceilings is None or limit <= value + tol:
                    break
                dominated = ceilings < value - 1.0e-11 * max(1.0, w.sum())
                required = (z == 0) & dominated[0]
                forbidden = (z == 0) & dominated[1]
                gone = int(required.sum() + forbidden.sum())
                if not gone:
                    break
                excluded += gone
                if np.any(required & forbidden):
                    return
                z[required] = 1
                z[forbidden] = -1
                if self.cost[z == 1].sum() > cap:
                    return
                z = self.tighten(z, cap)
            if limit > value and (z == 0).any():
                heapq.heappush(active, (-limit, work, z, floor, upper, g))

        visit(root, np.inf)
        while active and work + 2 <= nodes and -active[0][0] > value + tol:
            limit, _, z, lo, hi, g = heapq.heappop(active)
            j = self.split(z, w, lo, hi, g)
            for bit in (1, -1):
                child = z.copy()
                child[j] = bit
                visit(child, -limit)
        bound = max(value, -active[0][0] if active else value)
        return Result(
            best, value, bound, work, paths, turns, top, linear, improved, excluded, passes
        )
