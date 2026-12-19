"""Optimal nested passages with incomplete access to their predicted weights.

The uncertainty set allows zero or arbitrary measures of mass at most B_j
supported on phrases with midpoints in [left_j, right_j). The certificate is
for the exact solution and score of that model. See THEORY §§790–794.
"""

import operator
from dataclasses import dataclass

import numpy as np

from .guten import WIDTHS, check
from .guten_direct import values
from .guten_windows import exact, solve

SCALE = 1 << 40
CAPS = (0, 1, 2, 3, 4, 6, None)


def mass(scores):
    """Integer location mass with a fixed global saturation."""
    v = np.asarray(scores, "d")
    check(np.isfinite(v).all())
    return np.rint(np.exp(np.minimum(v - 6, 0)) * SCALE).astype("i8")


def ceilings(prior, delta):
    check(delta in CAPS)
    if delta is None:
        return np.full_like(prior, SCALE, dtype="i8")
    return mass(np.asarray(prior, "d") + delta)


@dataclass(frozen=True)
class Atoms:
    spans: np.ndarray
    weight: np.ndarray

    def audit(self, left, right, cap, n):
        s, w = self.spans, self.weight
        check(s.shape == (len(w), 2) and w.ndim == 1 and s.dtype.kind == w.dtype.kind == "i")
        check((w >= 0).all() and w.astype("d").sum() <= int(cap))
        a, b = s.T
        check(((0 <= a) & (a < b) & (b <= n)).all())
        mid = a.astype("i8") + b - 1
        check(((2 * left <= mid) & (mid < 2 * right)).all())
        return self

    def amount(self, x, widths):
        return values(self.spans, self.weight, x, widths)


def divide(spans, probabilities, amount):
    """Apply a cap before distributing mass. Never raise an individual weight."""
    a = exact(spans, "i4")
    q = np.asarray(probabilities, "d")
    m = operator.index(amount)
    check(0 <= m <= SCALE and q.ndim == 1 and a.shape == (len(q), 2))
    check((q >= 0).all() and abs(q.sum() - 1.0) <= 1e-11)
    k = np.floor(q * m).astype("i8")
    # Guard the budget against a possible overrun from floating point summation.
    check(int(k.sum()) <= m)
    mask = k > 0
    return Atoms(a[mask], k[mask])


@dataclass(frozen=True)
class Answer:
    x: np.ndarray
    gain: np.ndarray

    @property
    def total(self):
        return int(self.gain.sum())

    def same(self, other):
        return np.array_equal(self.x, other.x) and np.array_equal(self.gain, other.gain)


def best(s, w, n, widths):
    result = solve(s, w, n, widths)
    return Answer(result.start[0], result.gain[0])


def full(atoms, n, widths=WIDTHS):
    check(len(atoms) > 0)
    return best(
        np.concatenate([t.spans for t in atoms]),
        np.concatenate([t.weight for t in atoms]),
        n,
        widths,
    )


class Problem:
    """Only public information can enter the constructor."""

    def __init__(self, left, right, cap, n, widths=WIDTHS):
        self.left = exact(left, "i4")
        self.right = exact(right, "i4")
        self.cap = exact(cap, "i8")
        self.widths = exact(widths, "i4")
        self.n = operator.index(n)
        self.count = len(self.left)
        check(
            self.count >= 1
            and self.left.shape == self.right.shape == self.cap.shape == (self.count,)
        )
        check(((0 <= self.left) & (self.left < self.right) & (self.right <= self.n)).all())
        check((self.cap >= 0).all() and self.cap.astype("d").sum() <= (1 << 52))
        self.shift = int((self.right - self.left).max())
        check(self.n + self.shift <= 100000000)
        check(self.widths.ndim == 1 and len(self.widths) > 0 and (np.diff(self.widths) > 0).all())
        check(self.widths[0] > 0 and self.widths[-1] <= self.n)
        self.artificial = np.column_stack((self.right - 1, self.left + 1 + self.shift))

    def verify(self, j, terms):
        check(0 <= j < self.count)
        return terms.audit(int(self.left[j]), int(self.right[j]), self.cap[j], self.n)

    def pressure(self, x):
        start = np.asarray(x)[:, None]
        stop = start + self.widths[:, None]
        return self.cap * ((start < self.right) & (self.left < stop)).sum(0)

    def upper(self, seen):
        """One shifted integration gives the optimistic winner, including ties."""
        active = self.cap > 0
        if seen:
            active[list(seen)] = False
        d = self.shift
        s = np.concatenate([t.spans for t in seen.values()] + [self.artificial[active]])
        w = np.concatenate([t.weight for t in seen.values()] + [self.cap[active]])
        s[: len(s) - int(active.sum()), 1] += d
        pred = best(s, w, self.n + d, self.widths + d)
        return pred, self.pressure(pred.x) * active


@dataclass(frozen=True)
class Decision:
    answer: Answer
    order: tuple[int, ...]
    batches: tuple[int, ...]
    scores: tuple[int, ...]

    def price(self, work):
        return np.asarray(work)[list(self.order)].sum(0)


def inspect(problem, get, allowed=None):
    """Only get(index) can reveal a hidden answer. A prefix also pays for skipped sites."""
    if allowed is not None:
        allowed = tuple(operator.index(k) for k in allowed)
        check(
            len(allowed)
            and allowed[0] > 0
            and allowed[-1] == problem.count
            and np.all(np.diff(allowed) > 0)
        )
    seen = {}
    scores = []
    batches = []
    while True:
        winner, p = problem.upper(seen)
        check(not scores or scores[-1] >= winner.total)
        scores.append(winner.total)
        j = int(np.argmax(p))
        if p[j] == 0:
            return Decision(winner, tuple(seen), tuple(batches), tuple(scores))
        if allowed is None:
            fetch = (j,)
        else:
            first = int(np.flatnonzero(p)[0])
            k = next(b for b in allowed if b > first)
            fetch = range(len(seen), k)
        batches.append(len(fetch))
        for i in fetch:
            check(i not in seen)
            seen[i] = problem.verify(i, get(i))


@dataclass(frozen=True)
class Minimum:
    forced: tuple[int, ...]
    selected: tuple[int, ...]
    initial: int
    cost: int
    nodes: int
    branches: int


def minimum(problem, answers, prices, initial):
    """Exact offline lower bound. Hidden charges and responses are allowed *only here*."""
    paid = exact(prices, "i8")
    check(len(answers) == problem.count and paid.shape == (problem.count,) and (paid > 0).all())
    check(paid.astype("d").sum() <= 1 << 52)
    known = tuple(problem.verify(j, t) for j, t in enumerate(answers))
    optimum = full(known, problem.n, problem.widths)
    forced = np.flatnonzero(
        (problem.pressure(optimum.x) > 0) | (len(problem.widths) * problem.cap > optimum.total)
    )
    force = tuple(map(int, forced))
    incumbent = tuple(sorted(map(operator.index, initial)))
    check(len(incumbent) == len(set(incumbent)) and set(force).issubset(incumbent))
    check(all(0 <= j < len(known) for j in incumbent))

    def solve_set(order):
        return problem.upper({j: known[j] for j in order})

    def price(order):
        return int(paid[list(order)].sum())

    a, p = solve_set(incumbent)
    check(not p.any() and a.same(optimum))
    best_cost = price(incumbent)
    tree = set()
    branches = 0

    def branch(order, cost):
        nonlocal incumbent, best_cost, branches
        if cost >= best_cost or order in tree:
            return
        tree.add(order)
        optimistic, p = solve_set(order)
        if not p.any():
            check(optimistic.same(optimum))
            incumbent = order
            best_cost = cost
            return
        # The true winner has been fully revealed by force. Any remaining
        # violation must be suppressed at this very plan by a positive change.
        check(
            optimistic.total > optimum.total
            or (
                optimistic.total == optimum.total
                and tuple(optimistic.x[::-1]) < tuple(optimum.x[::-1])
            )
        )
        changes = []
        for j in map(int, np.flatnonzero(p)):
            drop = int(p[j]) - int(known[j].amount(optimistic.x, problem.widths).sum())
            check(drop >= 0)
            if drop:
                changes.append((j, drop))
        check(changes)
        branches += len(changes)
        for j, _ in sorted(changes, key=lambda pair: (-pair[1] / paid[pair[0]], pair[0])):
            branch(tuple(sorted((*order, j))), cost + int(paid[j]))

    branch(force, price(force))
    return Minimum(force, incumbent, price(force), best_cost, len(tree), branches)
