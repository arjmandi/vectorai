"""Assign an utterance to each chapter by its effect on all softmax retrieval probabilities."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import logsumexp

from .portrait import CAPS, ensure, rival_table

SCALE = 16.0
SMOOTH = 16.0
FAMILIES = ("match", "effect", "empty", "prior")
MODES = ("joint", "first", "mean", "own", "frozen")
PREVIOUS = ("specialist", "repeat", "half", "half_sum")


@dataclass(frozen=True)
class Policy:
    view: str
    weight: float
    mode: str = "joint"
    reverse: bool = False
    middle: bool = False
    restart: bool = False

    def checked(self):
        ensure(
            self.view in FAMILIES
            and np.isfinite(self.weight)
            and self.weight >= 0
            and self.mode in MODES
        )
        return self


def label(policy):
    p = policy.checked()
    name = p.view + "_" + p.mode + "_" + str(round(100 * p.weight))
    return (
        name
        + ("_reverse" if p.reverse else "")
        + ("_middle" if p.middle else "")
        + ("_restart" if p.restart else "")
    )


def validation():
    recipes = [
        *(
            Policy(v, r)
            for v in FAMILIES
            for r in ((0.25, 0.5, 1.0, 2.0) if v in FAMILIES[:2] else (0.5, 1.0))
        ),
        *(Policy(v, 0.0, "own") for v in FAMILIES),
        *(Policy("match", r, "mean") for r in (0.5, 1.0)),
    ]
    return {label(p): p for p in recipes}


def candidates(direct):
    return [
        k
        for k, p in validation().items()
        if (
            p.weight == 0 or p.mode == "mean"
            if direct
            else p.view in FAMILIES[:2] and p.mode == "joint"
        )
    ]


def test_set(main, control):
    v = validation()
    ensure(main in candidates(False) and control in candidates(True))
    p = v[main]
    group = (
        p,
        v[control],
        *(replace(p, mode=m) for m in MODES[1:]),
        replace(p, reverse=True),
        replace(p, middle=True),
        replace(p, restart=True),
        *(replace(p, view=k) for k in FAMILIES if k != p.view),
    )
    return {label(q): q for q in group}


def choose(values):
    def winner(direct):
        names = candidates(direct)
        floor = values["specialist"]["rougeL"] - 0.003
        feasible = [k for k in names if values[k]["rougeL"] >= floor]
        fields = ("top", "rougeL") if feasible else ("rougeL", "top")
        return max(feasible or names, key=lambda k: tuple(values[k][t] for t in fields))

    return winner(False), winner(True)


def comparison(logits):
    return np.trace(logits) - logsumexp(logits, axis=1).sum()


def price(h, j, p, mode):
    if mode == "joint":
        return h[:, j] - np.log1p(np.expm1(h) * p).sum(1)
    if mode == "first":
        return h[:, j] - h @ p
    if mode in ("mean", "frozen"):
        return h[:, j] - h.mean(1)
    ensure(mode == "own")
    return h[:, j]


def standard(v, mask=None):
    if mask is None:
        mask = slice(None)
    t = v[mask]
    return (v - t.mean()) / max(1e-6, t.std())


@dataclass
class Column:
    lo: int
    hi: int
    x: object
    q: np.ndarray
    numerator: np.ndarray
    norm: np.ndarray
    costs: np.ndarray
    density: np.ndarray
    scores: dict

    @classmethod
    def from_inputs(cls, j, src, q, w, forecasts):
        lo, hi = src.ranges[j]
        ix = slice(lo, hi)
        d = src.dictionary
        words = d.keys[d.ptr[j] : d.ptr[j + 1]]
        x = src.counts[ix][:, words].multiply(w[words]).tocsr()
        x.sort_indices()
        ensure(x.has_canonical_format and np.isfinite(x.data).all())
        query = q[words]
        numerator = x @ query * SCALE
        norm = np.asarray(x.multiply(x).sum(1)).ravel()
        scores = {
            k: np.column_stack([standard(v[ix, i]) for i in range(v.shape[1])])
            for k, v in forecasts.items()
        }
        scores["prior"] = standard(src.prior[ix])[:, None]
        return cls(
            lo, hi, x, query, numerator, norm, src.cost[ix], (src.cost[ix] + 4.0) ** 0.75, scores
        )

    def verify(self, selected):
        mass = self.x.T @ selected.astype(float)
        return (mass @ self.q) * (SCALE / np.sqrt(SMOOTH + mass @ mass))


def prepare(src, forecasts):
    d = src.dictionary
    table = rival_table(d, src.forecast)
    increase = 1 + 0.25 * np.log1p(d.count.astype(float))
    table[d.keys, d.doc] *= increase
    total = np.bincount(d.keys, d.count.astype(float))
    noise = np.bincount(d.keys, d.count * d.features[:, 16]) / total
    w = (1 - 0.90 * np.clip(noise, 0, 1)) * np.power(1 + d.inverse, 0.25)
    table *= w[:, None]
    table /= np.maximum(1e-12, np.linalg.norm(table, axis=0))
    ensure(np.isfinite(table).all() and (table >= 0).all() and (w > 0).all())
    return [Column.from_inputs(j, src, table, w, forecasts) for j in range(len(src.ranges))]


class Market:
    def __init__(self, columns):
        self.items = columns
        self.n = len(columns)
        self.vector = np.zeros((self.n, self.n))
        self.logits = np.zeros_like(self.vector)
        self.mass = [np.zeros(c.x.shape[1]) for c in columns]
        self.on = [np.zeros(len(c.costs), bool) for c in columns]
        self.squared = np.full(self.n, SMOOTH)
        self.used = np.zeros(self.n, int)
        self.loglik = -self.n * np.log(self.n)
        self.purchases = 0
        self.penalty = 0
        self.disagree = 0

    def probabilities(self, j):
        return np.exp(self.logits[:, j] - logsumexp(self.logits, axis=1))

    def propose(self, j, tier, cap, policy):
        c = self.items[j]
        active = ~self.on[j]
        eligible = active & (c.costs <= cap - self.used[j])
        if not eligible.any():
            return False
        norm = self.squared[j] + 2 * (c.x @ self.mass[j]) + c.norm
        means = (self.vector[:, j] + c.numerator) / np.sqrt(norm[:, None])
        h = means - self.logits[:, j]
        q = self.probabilities(j)
        idx = 1 if policy.middle else tier
        scores = c.scores[policy.view]
        match = scores[:, min(idx, scores.shape[1] - 1)]

        def rank(v):
            value = (
                match + policy.weight * standard(v / c.density, active) if policy.weight else match
            )
            return int(np.argmax(np.where(eligible, value, -np.inf)))

        update = c.numerator / np.sqrt(SMOOTH + c.norm[:, None]) if policy.mode == "frozen" else h
        row = rank(price(update, j, q, policy.mode))
        if policy.mode == "joint":
            self.disagree += int(row != rank(price(h, j, q, "first")))
        change = price(h[row : row + 1], j, q, "joint")[0]
        self.penalty += int(change < 0)
        self.loglik += change
        self.logits[:, j] = means[row]
        self.vector[:, j] += c.numerator[row]
        self.squared[j] = norm[row]
        a, b = c.x.indptr[row : row + 2]
        self.mass[j][c.x.indices[a:b]] += c.x.data[a:b]
        self.on[j][row] = True
        self.used[j] += c.costs[row]
        self.purchases += 1
        return True

    def level(self, k, cap, policy):
        active = np.ones(self.n, bool)
        while active.any():
            offers = np.where(active, self.used, cap + 1)
            j = self.n - 1 - int(offers[::-1].argmin()) if policy.reverse else int(offers.argmin())
            if not self.propose(j, k, cap, policy):
                active[j] = False
        direct = np.column_stack([c.verify(on) for c, on in zip(self.items, self.on, strict=True)])
        ensure(np.max(abs(direct - self.logits)) < 1e-9 and np.all(self.used <= cap))
        gap = abs(self.loglik - comparison(direct))
        ensure(gap < 1e-8)
        return np.concatenate(self.on), dict(
            changes=self.purchases,
            negative=self.penalty,
            disagree=self.disagree,
            potential=self.loglik,
            bits=(self.loglik / self.n + np.log(self.n)) / np.log(2.0),
            error=gap,
        )


def write(columns, policy):
    policy.checked()
    masks = []
    logs = []
    market = Market(columns)
    for k, cap in enumerate(CAPS):
        if k and policy.restart:
            market = Market(columns)
        mask, record = market.level(k, cap, policy)
        masks.append(mask)
        logs.append(record)
    positions = np.stack(masks)
    ensure(policy.restart or np.all(positions[:-1] <= positions[1:]))
    return positions, logs
