"""Learn where to spend neural observations. Resolve phrase distributions separately."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .guten import check
from .guten_inspect import Problem, full, mass

FAMILIES = ("initial", "second", "next")
ALLOWANCE = 2


@dataclass(frozen=True)
class Policy:
    family: str
    minimum: int
    maximum: int
    step: int

    def __post_init__(self):
        check(0 <= self.minimum <= self.maximum and self.step >= 0)
        if self.family == "fixed":
            check(self.minimum == self.maximum and self.step == 0)
        else:
            check(self.family in FAMILIES and self.minimum >= 1)

    @property
    def name(self):
        if self.family == "fixed":
            return f"fixed{self.maximum}"
        return f"{self.family}_{self.minimum}_{self.maximum}_{self.step}"

    def count(self, public, obtained):
        """How many ranked responses should be known after the next round?"""
        cur = len(obtained)
        check(cur <= self.maximum <= len(public))
        if self.family == "fixed" or cur == self.maximum:
            return self.maximum
        gap = self.step / 4
        if self.family == "initial":
            threshold = public[0] - gap
            return max(self.minimum, int(np.count_nonzero(public[: self.maximum] >= threshold)))
        if cur == 0:
            return self.minimum
        check(cur >= self.minimum)
        threshold = max(obtained) - gap
        if self.family == "second":
            if cur != self.minimum:
                return cur
            return max(cur, int(np.count_nonzero(public[: self.maximum] >= threshold)))
        return cur + int(public[cur] >= threshold)


def fixed(k):
    return Policy("fixed", k, k, 0)


def menu():
    return [Policy(*v) for v in product(FAMILIES, (1, 2), (4, 8, 16), range(17))]


def itinerary(policy, sorted_scores, answer):
    """Single-query reference with access to one observation at a time."""
    values = []
    batch = []
    while True:
        stop = policy.count(sorted_scores, values)
        if stop == len(values):
            return len(values), tuple(batch)
        batch.append(stop)
        for j in range(len(values), stop):
            values.append(min(float(answer(j)), float(sorted_scores[j]) + ALLOWANCE))


@dataclass(frozen=True)
class Purchased:
    order: np.ndarray
    turns: np.ndarray
    score: np.ndarray
    counts: np.ndarray

    @property
    def seen(self):
        return self.turns > 0


def acquire(policy, prior, fetch):
    """Fetch accepts just the current unobserved (row,column) pairs."""
    s = np.asarray(prior, "d")
    check(s.ndim == 2 and len(s) > 0 and s.shape[1] >= policy.maximum and np.isfinite(s).all())
    order = np.argsort(-s, axis=1, kind="stable")
    initial = np.take_along_axis(s, order, axis=1)
    counts = np.zeros(len(s), "i4")
    turns = np.zeros(s.shape, "i2")
    score = s.copy()
    turn = 0
    while True:
        rows, cols = [], []
        for i, k in enumerate(counts):
            stop = policy.count(initial[i], score[i, order[i, :k]])
            check(k <= stop <= s.shape[1])
            rows.extend([i] * (stop - k))
            cols.extend(order[i, k:stop])
            counts[i] = stop
        if not rows:
            break
        turn += 1
        i, j = np.array(rows, "i4"), np.array(cols, "i4")
        check(not turns[i, j].any() and turn <= s.shape[1])
        new = np.asarray(fetch(i, j), "d")
        check(new.shape == i.shape and np.isfinite(new).all())
        score[i, j] = np.minimum(new, s[i, j] + ALLOWANCE)
        turns[i, j] = turn
    check(np.array_equal(counts, (turns > 0).sum(axis=1)))
    return Purchased(order, turns, score, counts)


@dataclass(frozen=True)
class Display:
    answers: tuple
    steps: np.ndarray
    turns: np.ndarray
    credit: np.ndarray

    @property
    def starts(self):
        return np.stack([a.x for a in self.answers])

    @property
    def gains(self):
        return np.stack([a.gain for a in self.answers])


def resolve(left, right, n, score, fetch, *, eager=False, widths=None):
    """Expand only those distributions that occur in an optimistic winner."""
    cap = mass(score)
    check(cap.ndim == 2 and cap.shape == left.shape == right.shape and min(cap.shape) > 0)
    options = {} if widths is None else dict(widths=widths)
    tasks = [Problem(a, b, c, n, **options) for a, b, c in zip(left, right, cap, strict=True)]
    known = [{} for _ in tasks]
    answers = [None] * len(tasks)
    steps = np.zeros(len(tasks), "i4")
    turns = np.zeros(cap.shape, "i2")
    upper = np.full(len(tasks), 2**62, "i8")
    turn = 0
    while True:
        rows, cols = [], []
        for i, p in enumerate(tasks):
            if answers[i] is not None:
                continue
            if eager:
                if turn > 0:
                    answers[i] = full(tuple(known[i].values()), n, p.widths)
                    steps[i] = 1
                    continue
                request = np.arange(p.count)
            else:
                plan, possible = p.upper(known[i])
                steps[i] += 1
                check(plan.total <= upper[i])
                upper[i] = plan.total
                request = np.flatnonzero(possible)
                if not len(request):
                    answers[i] = plan
                    continue
            rows.extend([i] * len(request))
            cols.extend(request)
        if not rows:
            break
        turn += 1
        i, j = np.array(rows, "i4"), np.array(cols, "i4")
        check(not turns[i, j].any() and turn <= cap.shape[1])
        batch = fetch(i, j, cap[i, j])
        for r, k, atom in zip(i, j, batch, strict=True):
            check(k not in known[r])
            known[r][k] = tasks[r].verify(k, atom)
        turns[i, j] = turn
    check(all(a is not None for a in answers))
    return Display(tuple(answers), steps, turns, cap)
