"""Causal parallel exposure of monotone marginal rewards, with empirical score calibration."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit


def rates(start, step, count, alpha, grid=0):
    """Integral of t^-alpha on every consecutive packet. Optional left mesh."""
    if (
        not all(type(v) is int and v > 0 for v in (start, step, count))
        or not np.isfinite(alpha)
        or alpha < 0
        or type(grid) is not int
        or grid < 0
    ):
        raise ValueError("Check exposure schedule")
    x = start + step * np.arange(count, dtype="d")
    if alpha == 0:
        return np.full(count, step, "d")
    t = 1 - alpha
    if grid > 0:
        return (
            np.mean(np.power(x[:, None] + step * np.arange(grid)[None] / grid, -alpha), axis=1)
            * step
        )
    if t == 0:
        return np.log1p(step / x)
    return x**t * np.expm1(t * np.log1p(step / x)) / t


def top(scores, mode):
    y = np.asarray(scores, "d")
    if y.ndim < 2 or min(y.shape) < 1 or not np.isfinite(y).all():
        raise ValueError("Check paid scores")
    if mode == "gap":
        if y.shape[-1] < 2:
            raise ValueError("Two scores needed")
        s = np.partition(y, -2, axis=-1)
        return s[..., -1] - s[..., -2]
    return np.max(y, axis=-1)


@dataclass
class Need:
    sample: np.ndarray
    mode: str = "best"
    beta: float = 1.0
    floor: float = 0.0

    @classmethod
    def open(cls, scores, mode="best", beta=1.0, floor=0.0, prior=None):
        x = np.asarray(scores, "d")
        if (
            x.ndim != 2
            or mode not in ("best", "gap", "individual", "absolute", "prior")
            or not np.isfinite([floor, beta]).all()
            or not 0 <= floor <= 1
            or beta <= 0
        ):
            raise ValueError("Check rule")
        y = top(x, mode)
        if mode == "individual":
            y = x.ravel()
        if mode == "prior":
            y = np.asarray(prior, "d")
            if y.shape != (len(x),) or not np.isfinite(y).all():
                raise ValueError("Check prior")
        return cls(np.sort(y), mode, beta, floor)

    def evaluate(self, state):
        score = np.asarray(state, "d")
        if self.mode == "absolute":
            r = expit(9.0 - score)
        else:
            c = np.searchsorted(self.sample, score, side="left") + np.searchsorted(
                self.sample, score, side="right"
            )
            r = (len(self.sample) - 0.5 * c + 0.5) / (len(self.sample) + 1.0)
        return self.floor + (1.0 - self.floor) * r**self.beta

    def minimum(self):
        return float(self.evaluate(np.inf))


def validated(tariff, current, paid, remaining, low):
    w = np.asarray(tariff, "d")
    p = np.asarray(current, "d")
    d = np.asarray(paid)
    b = np.broadcast_to(np.asarray(low, "d"), p.shape)
    if (
        w.ndim != 1
        or not w.size
        or p.ndim != 1
        or not p.size
        or d.shape != p.shape
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or np.any(np.diff(w) > 0)
        or not np.isfinite(p).all()
        or not np.isfinite(b).all()
        or np.any(b < 0)
        or np.any(b > p)
        or d.dtype.kind not in "iu"
        or np.any(d < 0)
        or np.any(d > len(w))
        or not isinstance(remaining, (int, np.integer))
        or not 0 <= remaining <= len(w) * len(p) - d.sum()
    ):
        raise ValueError("Check remaining purchases")
    return w, p, d.astype("i"), b


def batch(tariff, current, paid, remaining, low=0.0):
    """Return all and only inevitable additions for independent unknown nonincreasing paths.

    At equal benefit the earlier queue row wins, then its earlier purchase.
    """
    w, p, d, b = validated(tariff, current, paid, remaining, low)
    if not remaining:
        return np.zeros_like(d)
    m = len(w)
    k = np.arange(m)[None]
    active = k >= d[:, None]
    if remaining == active.sum():
        return m - d
    hi = p[:, None] * w
    lo = np.where(k == d[:, None], p[:, None], b[:, None]) * w
    if not np.isfinite(hi).all():
        raise ValueError("Unbounded reward")
    # count competing upper values ahead of each lower, including priority ties.
    q, j = np.nonzero(active)
    a = hi[q, j]
    v = lo[q, j]
    n = len(q)
    # Within each query the lower queries precede equal upper points.
    order = np.lexsort((np.r_[q, q], -np.r_[v, a]))
    rank = np.empty(len(order), "i")
    rank[order] = np.cumsum(order >= n)
    # Higher values from the same chain are replaced by the exact number of
    # predecessors. A later possible high observation cannot overtake its own head.
    own = ((hi[:, None, :] > lo[:, :, None]) & active[:, None, :]).sum(2)
    before = rank[:n] - own[q, j] + j - d[q]
    chosen = before < remaining
    take = np.bincount(q[chosen], minlength=len(d))
    assert 0 < take.sum() <= remaining and np.all(chosen == (j < d[q] + take[q]))
    return take


def hindsight(values, remaining):
    v = np.asarray(values, "d")
    if (
        v.ndim != 2
        or not v.size
        or not np.isfinite(v).all()
        or v.min() < 0
        or np.any(np.diff(v, axis=1) > 0)
        or not 0 <= remaining <= v.size
    ):
        raise ValueError("Check reward paths")
    order = np.argsort(-v.ravel(), kind="stable")[:remaining]
    return np.bincount(order // v.shape[1], minlength=len(v))


@dataclass(frozen=True)
class Rule:
    start: int = 4
    step: int = 4
    alpha: float = 1.0
    beta: float = 1.0
    floor: float = 0.0
    mode: str = "best"
    update: bool = True

    def size(self, total, cap, n):
        if (
            self.start < 1
            or self.step < 1
            or (total - self.start) % self.step
            or self.start >= total
            or not self.start <= cap <= total
        ):
            raise ValueError("Incompatible allowance")
        return (total - self.start) // self.step, int((cap - self.start) * n // self.step)


def paths(z, rule, prior=None, grid=0):
    """Hindsight evaluation for audits only. The first state precedes all extra payments."""
    y = np.asarray(z, "d")
    n, total = y.shape
    m, _ = rule.size(total, total, n)
    f = Need.open(y[:, : rule.start], rule.mode, rule.beta, rule.floor, prior)
    if rule.mode == "prior":
        states = np.broadcast_to(np.asarray(prior)[:, None], (n, m))
    elif not rule.update:
        states = np.broadcast_to(top(y[:, : rule.start], rule.mode)[:, None], (n, m))
    else:
        z = np.stack([top(y[:, : rule.start + rule.step * j], rule.mode) for j in range(m)], axis=1)
        states = np.maximum.accumulate(z, axis=1)
    return f.evaluate(states) * rates(rule.start, rule.step, m, rule.alpha, grid)


def serve(n, total, cap, rule, get, prior=None, parallel=True, grid=0):
    """get(row indices, column indices) is called only after their purchase."""
    m, remaining = rule.size(total, cap, n)
    w = rates(rule.start, rule.step, m, rule.alpha, grid)
    seen = np.full((n, total), np.nan)
    paid = np.zeros(n, "i")
    history = []

    def expose(lo, hi):
        k = np.arange(total)[None]
        i, j = np.nonzero(
            (k >= np.broadcast_to(lo, n)[:, None]) & (k < np.broadcast_to(hi, n)[:, None])
        )
        assert np.isnan(seen[i, j]).all()
        ans = get(i, j)
        if np.shape(ans) != i.shape or not np.isfinite(ans).all():
            raise ValueError("Missing answer")
        seen[i, j] = ans
        history.append(len(i))

    expose(0, rule.start)
    first = seen[:, : rule.start]
    f = Need.open(first, rule.mode, rule.beta, rule.floor, prior)
    state = np.asarray(prior, "d") if rule.mode == "prior" else top(first, rule.mode)
    while remaining:
        r = f.evaluate(state)
        if parallel:
            low = f.minimum() if rule.update and rule.mode != "prior" else r
            buy = batch(w, r, paid, remaining, low)
        else:
            scores = r * np.r_[w, -1.0][paid]
            scores[paid == m] = -np.inf
            buy = np.zeros(n, "i")
            buy[scores.argmax()] = 1
        lo = rule.start + rule.step * paid
        expose(lo, lo + rule.step * buy)
        if rule.update and rule.mode != "prior":
            for j in np.flatnonzero(buy):
                # Include each intermediate state, even in a certified parallel round.
                for k in range(1, buy[j] + 1):
                    h = lo[j] + rule.step * k
                    state[j] = max(state[j], float(top(seen[j : j + 1, :h], rule.mode)[0]))
        paid += buy
        remaining -= int(buy.sum())
    selected = rule.start + rule.step * paid
    assert sum(history) == selected.sum() <= n * cap
    assert np.array_equal(np.isfinite(seen), np.arange(total)[None] < selected[:, None])
    return selected, seen, history
