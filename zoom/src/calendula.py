"""Exact interval sweep for a shared third-class offset. Original tie order is binding."""

from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .edelweiss import integer
from .guten import check
from .lilac import structure
from .lilac_grade import normalized
from .myrtle import labels

ADJUST = ("zero", "worst", "individual", "retain", "development", "training")
GOAL = np.array([564, 609, 608])
SETS = (
    "groups",
    "quartets",
    "rows",
    "scope",
    "unknown_scope",
    "binary_scope",
    "outside_scope",
    "rest_scope",
)


@dataclass(frozen=True)
class Margins:
    rank: np.ndarray
    binary: np.ndarray
    edges: tuple
    scale: int

    @classmethod
    def make(cls, z):
        check(z.ndim == 3 and z.shape[1:] == (4, 3))
        scores, scale = integer(z.reshape(-1, 3))
        diff = np.array([max(i, j) - k for i, j, k in scores], dtype=object).reshape(len(z), 4)
        edges = tuple(sorted(set(diff[:, 1:].ravel())))
        lookup = {v: j for j, v in enumerate(edges)}
        rank = np.array([lookup[v] for v in diff[:, 1:].ravel()], "i").reshape(len(z), 3)
        return cls(rank, z[:, :, :2].argmax(2).astype("i"), edges, scale)

    @property
    def zero(self):
        return bisect_left(self.edges, 0)

    @property
    def size(self):
        return len(self.edges) + 1

    def choose(self, i):
        check(0 <= i < self.size)
        if i == self.zero:
            return Fraction(0)
        if i == 0:
            return Fraction(self.edges[0] - self.scale, self.scale)
        if i == self.size - 1:
            return Fraction(self.edges[-1] + self.scale, self.scale)
        return Fraction(self.edges[i - 1] + self.edges[i], 2 * self.scale)

    def cut(self, offset):
        return bisect_left(self.edges, Fraction(offset) * self.scale)

    def predictions(self, at):
        check(0 <= at < self.size)
        return np.where(self.rank < at, 2, self.binary[:, 1:])

    def intervals(self, y):
        check(len(y) == len(self.rank) and np.isin(y, [-1, 0, 1, 2]).all())
        target = y[:, None]
        lower = np.where(target == 2, self.rank + 1, 0)
        right = np.where(
            target == 2, self.size - 1, np.where(target == self.binary[:, 1:], self.rank, -1)
        )
        return Bounds(lower, right, self.size)


def cases(raw):
    q = structure(raw)
    y = labels(raw)
    scopes = [
        (g[0], g[2])
        for g in q.values()
        if 0 in g and 2 in g and normalized(raw[g[0]]["label"]) != normalized(raw[g[2]]["label"])
    ]
    groups = [list(v.values()) for v in q.values()]
    classes = {k: [] for k in SETS[4:]}
    for i, j in scopes:
        k = (
            "outside_scope"
            if min(y[i], y[j]) < 0
            else "unknown_scope"
            if max(y[i], y[j]) == 2
            else "binary_scope"
        )
        classes[k].append((i, j))
        if k != "unknown_scope":
            classes["rest_scope"].append((i, j))
    units = dict(
        groups=groups,
        quartets=[g for g in groups if len(g) == 4],
        rows=[[i] for i in range(len(y))],
        scope=scopes,
        **classes,
    )
    return y, {
        k: np.asarray([list(g) + [g[0]] * (4 - len(g)) for g in v], "i").reshape(-1, 4)
        for k, v in units.items()
    }


@dataclass(frozen=True)
class Bounds:
    left: np.ndarray
    right: np.ndarray
    size: int

    def gather(self, ids):
        return Bounds(self.left[ids].max(axis=1), self.right[ids].min(axis=1), self.size)

    def through(self):
        return Bounds(self.left.max(1, keepdims=True), self.right.min(1, keepdims=True), self.size)

    def correct(self, k):
        return (self.left <= k) & (k <= self.right)

    def tally(self, mask=None):
        active = self.left <= self.right
        if mask is not None:
            active &= mask
        width = active.shape[1]
        with_width = np.arange(width) * (self.size + 1)
        plus = (self.left + with_width)[active]
        minus = (self.right + with_width + 1)[active]
        edges = width * (self.size + 1)
        counts = np.bincount(plus, minlength=edges) - np.bincount(minus, minlength=edges)
        value = np.cumsum(counts.reshape(width, -1), axis=1)
        check((value[:, -1] == 0).all() and (value >= 0).all())
        return value[:, :-1].T


def best(*criteria):
    idx = np.arange(len(criteria[0]))
    for x in criteria:
        idx = idx[x[idx] == x[idx].max()]
    return int(idx[0])


def select(m, y, groups, targets):
    raw = m.intervals(y)
    b = raw.gather(groups)
    total = b.tally()
    baseline = total[m.zero]
    gap = total - baseline
    changes = np.r_[0, np.bincount(m.rank.ravel()).cumsum()]
    quiet = -abs(changes - changes[m.zero])
    grouped = total.sum(1)
    individual = raw.tally().sum(1)
    safe = (b.tally(b.correct(m.zero)) == baseline).all(1)
    picks = [
        m.zero,
        best(gap.min(1), grouped, individual, quiet),
        best(individual, grouped, quiet),
        best(safe.astype(int), grouped, individual, quiet),
    ]
    for positive, n in targets:
        picks.append(best(-abs(n * changes - positive * m.rank.size), quiet))
    check(len(picks) == len(ADJUST) and safe[picks[3]])
    result = []
    for policy, k in zip(ADJUST, picks, strict=True):
        offset = m.choose(k)
        check(m.cut(offset) == k)
        check((total[k] == b.correct(k).sum(0)).all())
        check((m.predictions(k) == y[:, None]).sum() == individual[k])
        result.append(
            dict(
                policy=policy,
                offset=str(offset),
                rank=k,
                points=m.size,
                short=int(total[k, 0]),
                middle=int(total[k, 1]),
                long=int(total[k, 2]),
                total=int(grouped[k]),
                individual=int(individual[k]),
                changed=int(-quiet[k]),
                unknown=int(changes[k]),
                safe=int(safe[k]),
            )
        )
    return result


def ceiling(m, y, units):
    raw = m.intervals(y)
    results = []
    for key in SETS:
        b = raw.gather(units[key])
        x = b.tally()
        same = b.through()
        u = same.tally()[:, 0]
        base = b.correct(m.zero)
        keep = b.tally(base) == x[m.zero]
        allkeep = same.tally(same.correct(m.zero))[:, 0] == u[m.zero]
        for j, w in enumerate(("48", "112", "224", "through")):
            z = x[:, j] if j < 3 else u
            eligible = keep[:, j] if j < 3 else allkeep
            hit = b if j < 3 else same
            i = j if j < 3 else 0
            per_question = (hit.left[:, i] <= hit.right[:, i]).sum()
            k = best(z, -np.abs(np.arange(len(z)) - m.zero))
            old = hit.correct(m.zero)[:, i]
            now = hit.correct(k)[:, i]
            check(old.sum() == z[m.zero] and now.sum() == z[k] and now.sum() <= per_question)
            results.append(
                dict(
                    group=key,
                    width=w,
                    n=len(old),
                    original=int(old.sum()),
                    global_best=int(now.sum()),
                    gain=int((~old & now).sum()),
                    loss=int((old & ~now).sum()),
                    no_loss=int(z[eligible].max()),
                    per_question=int(per_question),
                )
            )
        if key == "groups":
            target = best((x - GOAL).min(1), x.sum(1), -abs(np.arange(len(x)) - m.zero))
            minimax = dict(
                margin=int((x[target] - GOAL).min()),
                short=int(x[target, 0]),
                middle=int(x[target, 1]),
                long=int(x[target, 2]),
                common_safe=int(x[keep.all(1)].sum(1).max()),
            )
    return results, minimax
