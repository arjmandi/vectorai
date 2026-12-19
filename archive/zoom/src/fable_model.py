"""Fit the path law and strong, separate marginal alternatives on fitting stories only."""

from dataclasses import dataclass
from itertools import product
from time import perf_counter as clock

import numpy as np
from scipy.special import expit, softmax

from .fable import Path, check

BUDGETS = ("word", "dense", "joint")
HEADS = ("first", "sample", "member", "more", "next")
MIX = (0.0, 0.5, 0.75)
ODDS = (0.5, 1.0, 2.0)
RULES = {f"path{int(100 * t)}_{int(100 * m)}": (t, m) for t, m in product(MIX, ODDS)}
SEED = 68493


@dataclass
class Fit:
    values: np.ndarray
    member: np.ndarray
    first: np.ndarray
    sizes: np.ndarray
    exposed: np.ndarray
    more: np.ndarray
    edges: np.ndarray
    linked: np.ndarray
    groups: np.ndarray

    @classmethod
    def rows(cls, panel, marks):
        q, n = panel.shape
        mask = np.zeros((q, n), dtype="f")
        first = np.zeros_like(mask)
        known = []
        later = []
        x = []
        y = []
        groups = []
        check(len(marks) == q)
        for i, v in enumerate(marks):
            check(len(v) > 0 and v == sorted(set(v)) and 0 <= v[0] <= v[-1] < n)
            first[i, v[0]] = 1
            mask[i, v] = 1
            for k, j in enumerate(v):
                if j == n - 1:
                    continue
                known.append(i * n + j)
                later.append(k + 1 < len(v))
                if later[-1] and j + 2 < n:
                    count = n - j - 1
                    groups.append(count)
                    x.extend((i, j, h) for h in range(j + 1, n))
                    y.extend(h == v[k + 1] for h in range(j + 1, n))
        if x:
            edges = panel.examples(*np.array(x).T)
        else:
            edges = np.zeros((0, 4 * panel.edge.shape[-1] + 12), dtype="f")
        return cls(
            panel.local.reshape(q * n, -1),
            mask.ravel(),
            first.ravel(),
            np.full(q, n),
            np.array(known, int),
            np.array(later, "f"),
            edges,
            np.array(y, "f"),
            np.array(groups, int),
        )

    @classmethod
    def join(cls, records):
        check(len(records) > 0)

        def cat(k):
            return np.concatenate([getattr(z, k) for z in records])

        start = np.r_[0, np.cumsum([len(z.values) for z in records])]
        return cls(
            cat("values"),
            cat("member"),
            cat("first"),
            cat("sizes"),
            np.concatenate([z.exposed + start[i] for i, z in enumerate(records)]),
            cat("more"),
            cat("edges"),
            cat("linked"),
            cat("groups"),
        )

    def data(self, key):
        if key == "more":
            return self.values[self.exposed], self.more, None
        if key == "next":
            return self.edges, self.linked, self.groups
        if key == "member":
            return self.values, self.member, None
        if key == "first":
            return self.values, self.first, self.sizes
        check(key == "sample")
        m = np.add.reduceat(self.member, np.r_[0, np.cumsum(self.sizes[:-1])])
        return self.values, self.member / np.repeat(m, self.sizes), self.sizes


class LogChoice:
    def __init__(self, y, groups):
        self.target = np.asarray(y, dtype=float)
        self.groups = np.asarray(groups, int)
        check(np.all(self.groups >= 2) and sum(self.groups) == len(y) and len(y) > 0)
        self.start = np.r_[0, np.cumsum(self.groups[:-1])]
        check(
            np.all(self.target >= 0)
            and np.allclose(np.add.reduceat(self.target, self.start), 1.0, rtol=1.0e-6)
        )
        self.target = self.target / np.repeat(np.add.reduceat(self.target, self.start), self.groups)

    def probability(self, z):
        exp = np.exp(z - np.repeat(np.maximum.reduceat(z, self.start), self.groups))
        return exp / np.repeat(np.add.reduceat(exp, self.start), self.groups)

    def __call__(self, z, _):
        p = self.probability(z)
        return p - self.target, np.maximum(p * (1 - p), 1.0e-7)


def train(model_key, record, steps=None):
    import lightgbm as lgb

    x, y, groups = record.data(model_key)
    check(x.ndim == 2 and len(x) == len(y) and np.isfinite(x).all() and len(x) > 0)
    small = model_key in ("more", "next")
    rounds = steps if steps is not None else (90 if small else 160)
    dataset = lgb.Dataset(x, label=y)
    params = dict(
        objective="binary" if groups is None else LogChoice(y, groups),
        metric="None",
        learning_rate=0.075,
        max_depth=4,
        num_leaves=12 if small else 15,
        lambda_l2=2.0,
        min_data_in_leaf=24 if small else 75,
        verbosity=-1,
        max_bin=79,
        num_threads=1,
        force_col_wise=True,
        deterministic=True,
        seed=SEED,
    )
    t0 = clock()
    model = lgb.train(params, dataset, num_boost_round=rounds)
    end = clock() - t0
    z = model.predict(x, raw_score=True, num_threads=1)
    if groups is None:
        loss = np.logaddexp(0.0, z) - y * z
        correct = (z >= 0) == y
        n = len(x)
    else:
        obj = params["objective"]
        p = obj.probability(z)
        loss = -np.add.reduceat(obj.target * np.log(np.maximum(1e-30, p)), obj.start)
        same = p == np.repeat(np.maximum.reduceat(p, obj.start), groups)
        correct = np.add.reduceat(y * same, obj.start) / np.add.reduceat(
            same.astype(float), obj.start
        )
        n = len(groups)
    return model, dict(
        head=model_key,
        rows=len(x),
        groups=n,
        features=x.shape[1],
        steps=rounds,
        trees=model.num_trees(),
        loss=loss.mean(),
        accuracy=correct.mean(),
        seconds=end,
    )


def forecast(panel, models):
    q, n = panel.shape
    x = panel.local.reshape(q * n, -1)
    t = clock()
    score = {
        k: models[k].predict(x, num_threads=1, raw_score=True).reshape(q, n) for k in HEADS[:-1]
    }
    stop = clock()
    reach = np.zeros((q, n, n))
    # With one possible destination its conditional probability is exactly one.
    reach[:, -2, -1] = 1.0
    left, right = np.triu_indices(n, 1)
    yes = left < n - 2
    left, right = left[yes], right[yes]
    if len(left):
        chunks = max(1, 8192 // len(left))
        for lo in range(0, q, chunks):
            r = np.arange(lo, min(q, lo + chunks))
            a = np.repeat(r, len(left))
            b = np.tile(left, len(r))
            c = np.tile(right, len(r))
            rows = panel.examples(a, b, c)
            z = models["next"].predict(rows, num_threads=1, raw_score=True)
            sizes = np.tile(np.arange(n - 1, 1, -1), len(r))
            start = np.r_[0, np.cumsum(sizes[:-1])]
            exp = np.exp(z - np.repeat(np.maximum.reduceat(z, start), sizes))
            reach[a, b, c] = exp / np.repeat(np.add.reduceat(exp, start), sizes)
    check(np.max(abs(reach[:, :-1].sum(-1) - 1)) < 1e-10)
    return {**score, "reach": reach}, dict(section_s=stop - t, edge_s=clock() - stop)


def laws(scores, name):
    f, o = RULES[name]
    a = softmax((1 - f) * scores["first"] + f * scores["sample"], axis=1)
    more = expit(scores["more"] + np.log(o))
    more[:, -1] = 0.0
    b = scores["reach"] * more[:, :, None]
    return [Path(x, y, 1 - z) for x, y, z in zip(a, b, more, strict=True)]


def independent(prob):
    p = np.asarray(prob, dtype=float)
    check(len(p) > 0 and p.ndim == 1 and np.all((0 <= p) & (p <= 1)) and p.max() > 0)
    n = len(p)
    b = np.zeros((n, n))
    start = np.empty(n)
    e = np.ones(n)
    # First success among each suffix. Only the initial row conditions on a hit.
    cur = 1.0
    for j in range(n):
        start[j] = cur * p[j]
        b[:j, j] = e[:j] * p[j]
        e[:j] *= 1 - p[j]
        cur *= 1 - p[j]
    return Path(start / start.sum(), b, e)


def additive(weights):
    w = np.asarray(weights, dtype=float)
    check(w.ndim == 1 and len(w) > 0 and w.min() >= 0 and np.isfinite(w).all())
    a = w / w.sum() if w.max() > 0 else np.full(len(w), 1 / len(w))
    return Path(a, np.zeros((len(w), len(w))), np.ones(len(w)))
