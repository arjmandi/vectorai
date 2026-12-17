"""Price a finite field of future replies. See THEORY §§842–845."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.special import ndtr, ndtri

from .defer import ALLOWANCE, Purchased
from .guten import check
from .native import extension

MAX = 8
FAMILIES = ("batch", "twice", "step", "one")
TEMPERATURES = (0.75, 1.0, 1.5)
SIGNALS = (1.0, 2.0, 3.0)
CREDITS = (0.90, 0.975, 1.0)
PRICES = (
    0.001,
    0.002,
    0.003,
    0.004,
    0.005,
    0.0075,
    0.01,
    0.0125,
    0.015,
    0.02,
    0.025,
    0.03,
    0.04,
    0.05,
    0.06,
    0.08,
    0.10,
)
RESOLUTIONS = (1, 2, 4, 8, 16, 32, 64, 128)
BASE = 8
BUFFER = 1e-10


@dataclass(frozen=True)
class Rule:
    family: str
    temperature: float
    signal: float
    credit: float
    price: float

    def __post_init__(self):
        check(self.family in FAMILIES and self.temperature > 0 and self.signal > 0)
        check(0 <= self.credit <= 1 and self.price >= 0)
        check(np.isfinite([self.temperature, self.signal, self.credit, self.price]).all())

    @property
    def name(self):
        return "_".join(
            [
                self.family,
                *(format(x, "g") for x in (self.temperature, self.signal, self.credit, self.price)),
            ]
        )

    def horizon(self, seen):
        check(0 <= seen < MAX)
        return 1 if self.family == "one" else MAX - seen


RULES = tuple(Rule(*v) for v in product(FAMILIES, TEMPERATURES, SIGNALS, CREDITS, PRICES))
LOOKUP = {p.name: p for p in RULES}
check(len(LOOKUP) == len(RULES))


def probability(lo, hi, mu):
    """Use upper tails to avoid subtracting two values close to one."""
    a, b = np.asarray(lo) - mu, np.asarray(hi) - mu
    check((a <= b).all())
    return np.where(a > 0, ndtr(-a) - ndtr(-b), ndtr(b) - ndtr(a))


@lru_cache(maxsize=100)
def experiment(signal, m):
    """Null histogram and worst loss of any positive-part payoff in the partition."""
    check(0 < signal <= 4 and m > 0 and m <= 4096 and m & (m - 1) == 0)
    arcs = ndtri(np.linspace(0, 1, m + 1))
    lo, hi = arcs[:-1], arcs[1:]
    u = signal * 0.5
    q = probability(lo, hi, -u)
    check((q > 0).all() and abs(q.sum() - 1) < 1e-13)
    a = probability(lo, hi, u)
    check(np.allclose(a, q[::-1], atol=2e-15, rtol=1e-10))
    r = q[::-1] / q
    pivot = np.log(r) / signal
    check((lo <= pivot).all() and (pivot <= hi).all() and (np.diff(r) > 0).all())
    gap = probability(pivot, hi, u) - r * probability(pivot, hi, -u)
    check((gap >= -1e-13).all() and (gap <= a + 1e-13).all())
    q.setflags(write=False)
    return q, float(max(0, gap.max()))


def normal(x, y, signal):
    """Expected choice between one observed candidate and an outside option."""
    check(x >= 0 and y >= 0 and signal > 0)
    if min(x, y) == 0:
        return max(x, y)
    z = (np.log(x) - np.log(y)) / signal
    return x * ndtr(signal / 2 + z) + y * ndtr(signal / 2 - z)


@dataclass(frozen=True)
class State:
    pending: np.ndarray
    paid: np.ndarray

    @property
    def mass(self):
        x = self.pending[:, :-1].cumsum(1)
        return np.column_stack((np.zeros(len(x)), x))

    def subset(self, where):
        return State(self.pending[where], self.paid[where])

    def evaluate(self, signal, credit, m):
        law, _ = experiment(signal, m)
        return extension("cedar").values(self.pending, self.paid, law, credit)


def state(ordered, seen, temperature, n):
    """Only entries before seen can be changed by earlier observations."""
    s = np.asarray(ordered, "d")
    check(s.ndim == 2 and len(s) > 0 and 0 <= seen < seen + n < s.shape[1] and np.isfinite(s).all())
    check(
        temperature > 0 and np.isfinite(temperature) and (np.diff(s[:, seen:], axis=1) <= 0).all()
    )
    p = np.exp((s - s.max(axis=1, keepdims=True)) / temperature)
    p /= p.sum(1, keepdims=True)
    b = p[:, :seen].max(axis=1, initial=0)
    return State(np.ascontiguousarray(p[:, seen : seen + n + 1]), b)


def choose(v, price):
    check(v.ndim == 2 and v.shape[1] >= 2 and np.isfinite(v).all() and price >= 0)
    net = v - np.arange(v.shape[1]) * price
    # Prefer the smallest maximizer, with a tiny tolerance for equality in a
    # constant experiment. Used identically in all finite-reference decisions.
    return (net >= net.max(1, keepdims=True) - 1e-14).argmax(1)


def action(rule, s, k, m=BASE):
    query = state(s, k, rule.temperature, rule.horizon(k))
    return choose(query.evaluate(rule.signal, rule.credit, m), rule.price)


def acquire(rule, prior, fetch, m=BASE, observe=None):
    """No reply is visible until its (question, location) is purchased."""
    s = np.asarray(prior, "d")
    check(s.ndim == 2 and len(s) > 0 and s.shape[1] > MAX and np.isfinite(s).all())
    order = np.argsort(-s, axis=1, kind="stable")
    turns = np.zeros(s.shape, "i2")
    score = s.copy()
    active = np.arange(len(s))
    for k in range(MAX):
        x = np.take_along_axis(score[active], order[active], axis=1)
        desired = action(rule, x, k, m)
        if observe is not None:
            observe(active, k, x, desired)
        full = rule.family == "batch" or (rule.family == "twice" and k > 0)
        count = desired if full else np.minimum(desired, 1)
        if not count.any():
            break
        a, b = np.nonzero(np.arange(MAX - k)[None, :] < count[:, None])
        i = active[a]
        j = order[i, b + k]
        check(not turns[i, j].any() and np.all(score[i, j] == s[i, j]))
        reply = np.asarray(fetch(i, j), "d")
        check(reply.shape == i.shape and np.isfinite(reply).all())
        score[i, j] = np.minimum(reply, s[i, j] + ALLOWANCE)
        turns[i, j] = k + 1
        if full:
            break
        active = active[count > 0]
    return Purchased(order, turns, score, (turns > 0).sum(1, dtype="i4"))


def prefixes(s, t, steps=MAX):
    """Counterfactual states. This routine is outside the live reader."""
    check(s.shape == t.shape and s.ndim == 2 and s.shape[1] > MAX and 0 < steps <= MAX)
    order = np.argsort(-s, axis=1, kind="stable")
    new = np.minimum(t, s + ALLOWANCE)
    x = np.take_along_axis(s, order, axis=1)
    for k in range(steps):
        yield k, x.copy()
        x[:, k] = new[np.arange(len(x)), order[:, k]]


def trace(rule, states, m):
    """Evaluate every price from the same prior and physically available prefixes."""
    check(len(states) == MAX)
    scores = []
    prices = np.asarray(PRICES)
    for k, x in enumerate(states):
        n = rule.horizon(k)
        v = state(x, k, rule.temperature, n).evaluate(rule.signal, rule.credit, m)
        net = v[:, :, None] - np.arange(n + 1)[None, :, None] * prices[None, None, :]
        count = (net >= net.max(1, keepdims=True) - 1e-14).argmax(1)
        scores.append(count)
        if rule.family == "batch" or (k == 1 and rule.family == "twice"):
            break
    if rule.family == "batch":
        ans = scores[0]
        return ans, (ans > 0).astype(int)
    if rule.family == "twice":
        take = scores[0] > 0
        return np.where(take, 1 + scores[1], 0), take.astype(int) + (take & (scores[1] > 0))
    paid = np.logical_and.accumulate(np.stack(scores) > 0, axis=0).sum(axis=0)
    return paid, paid.copy()


def settle(query, signal, credit, price, depths, heuristic=False):
    """Compute each surviving row from scratch and charge every attempted event."""
    levels = tuple(depths)
    check(
        levels
        and all(m in RESOLUTIONS for m in levels)
        and all(j > i for i, j in zip(levels, levels[1:], strict=False))
    )
    n = len(query.pending)
    active = np.arange(n)
    count = np.full(n, -1, "i4")
    depth = np.zeros(n, "i4")
    events = np.zeros(n, "i8")
    mass = query.mass
    index = np.arange(mass.shape[1])
    for m in levels:
        v = query.subset(active).evaluate(signal, credit, m)
        best = choose(v, price)
        events[active] += m * (len(index) - 1)
        upper = v - index * price + experiment(signal, m)[1] * mass[active]
        rows = np.arange(len(best))
        lower = v[rows, best] - price * best
        upper[rows, best] = -np.inf
        definite = lower - BUFFER > upper.max(1) + BUFFER
        stop = (best == count[active]) if heuristic else definite
        if m == levels[-1]:
            stop[:] = True
        count[active] = best
        depth[active] = m
        active = active[~stop]
        if not len(active):
            break
    check((count >= 0).all() and (depth > 0).all() and (events > 0).all())
    return count, depth, events
