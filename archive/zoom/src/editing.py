"""Nested relevance ratios for literal progressive reading. All inputs are document-side predictions."""

from dataclasses import dataclass
from functools import cached_property, wraps

import numpy as np

from .accounts import best_ratio, choose, field, objective
from .accounts_kernel import kernel


def memo(func):
    """Keep predictions for one document during the grid search."""

    @wraps(func)
    def call(self, *args):
        key = (func.__name__, *args)
        if key not in self.cache:
            self.cache[key] = func(self, *args)
        return self.cache[key]

    return call


@dataclass(frozen=True)
class Credit:
    unary: np.ndarray
    pair: np.ndarray
    target: float

    def change(self, what, order):
        if what == "linked":
            return self
        if what == "none":
            return Credit(self.unary, np.zeros_like(self.pair), self.target)
        if what == "shuffle":
            return Credit(self.unary, self.pair[order], self.target)
        if what == "marginal":
            return Credit(
                self.unary + 0.5 * (np.r_[0, self.pair] + np.r_[self.pair, 0]),
                np.zeros_like(self.pair),
                self.target,
            )
        raise ValueError(what)


class Editor:
    def __init__(self, words, est, caps=(48, 144), seed=909):
        self.words = np.asarray(words, int)
        self.y = np.asarray(est, float)
        if (
            self.y.shape != (len(words), 2, 6)
            or not np.isfinite(self.y).all()
            or (self.words <= 0).any()
        ):
            raise ValueError("Malformed credits")
        self.caps = caps
        self.n = len(words)
        self.order = np.random.default_rng(seed + self.n).permutation(self.n - 1)
        self.cache = {}

    @cached_property
    def title(self):
        feasible = np.flatnonzero(self.words <= self.caps[0])
        if not len(feasible):
            return ()
        return (int(feasible[np.argmax(self.y[feasible, 0, 2])]),)

    @memo
    def credit(self, j, mix, edge, scale, link):
        x = np.maximum(self.y[:, j], 0.0)
        scores = x[:, 0] * mix + (1 - mix) * x[:, 1]
        bonus = (x[:-1, 3] * mix + (1 - mix) * x[:-1, 4]) * edge
        target = np.exp(np.clip(np.median(x[:, 5]), 1.0, 7.0)) * scale
        return Credit(scores, bonus, target).change(link, self.order)

    @memo
    def shared(self, mix, edge, link, ratio):
        a, b = [self.credit(j, mix, edge, 1.0, link) for j in range(2)]
        weights = [
            fraction / max(0.1, f.unary.mean()) for fraction, f in [(ratio, a), (1 - ratio, b)]
        ]
        return field(
            self.words,
            a.unary * weights[0] + b.unary * weights[1],
            a.pair * weights[0] + b.pair * weights[1],
        )

    @memo
    def level(self, j, mix, edge, link, locked):
        vals = self.credit(j, mix, edge, 1.0, link)
        return field(self.words, vals.unary, vals.pair, locked)

    @memo
    def solo(self, j, mix, edge, scale, link, locked):
        u = self.level(j, mix, edge, link, locked)
        v = self.credit(j, mix, edge, scale, link)
        active = np.isinf(u)
        t = best_ratio(
            self.words, u, v.target + self.words[active].sum(), objective(active, v.unary, v.pair)
        )
        return choose(self.words, u, self.caps[j], t - 1.0e-12, locked)

    @memo
    def best(self, j, mix, edge, scale, link, locked):
        v = self.credit(j, mix, edge, scale, link)
        return tuple(kernel().one(self.words, v.unary, v.pair, self.caps[j], v.target, locked)[0])

    def joint(self, mix=0.5, edge=0.5, scale=1.0, link="linked", weight=1.0, limit=0):
        a, b = [self.credit(j, mix, edge, scale, link) for j in range(2)]
        return kernel().joint(
            self.words,
            a.unary,
            b.unary,
            a.pair,
            b.pair,
            *self.caps,
            a.target,
            b.target,
            limit,
            1.0e-11,
            weight,
        )

    def path(self, kind, mix=0.5, edge=0.5, scale=1.0, link="linked", weight=1.0, limit=0):
        if kind == "front":
            score = self.n - np.arange(self.n)
            a = choose(self.words, score, self.caps[0], limit=1)
            return a, choose(self.words, score, self.caps[1], required=a)
        if kind == "lead":
            score = self.n - np.arange(self.n)
            x = choose(self.words, score, self.caps[0])
            return x, choose(self.words, score, self.caps[1], required=x)
        if kind == "joint":
            a, b, *_ = self.joint(mix, edge, scale, link, weight, limit)
            return tuple(a), tuple(b)
        if kind == "single":
            u = self.shared(mix, edge, link, weight)
            r = [self.credit(j, mix, edge, scale, link).target for j in range(2)]
            first = choose(self.words, u, self.caps[0], best_ratio(self.words, u, min(r)) - 1.0e-12)
            return first, choose(
                self.words, u, self.caps[1], best_ratio(self.words, u, max(r)) - 1.0e-12, first
            )
        if kind not in {"anchor", "hierarchy", "independent", "greedy", "lock", "free"}:
            raise ValueError(kind)
        solver = self.solo if kind in {"anchor", "hierarchy", "independent"} else self.best
        p = (mix, edge, scale, link)
        a = self.title if kind in {"anchor", "lock"} else solver(0, *p, ())
        return a, solver(1, *p, () if kind in {"independent", "free"} else a)
