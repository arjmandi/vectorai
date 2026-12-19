"""Build the display rewards from the fixed role field and two frozen prior readers."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .lupine import Space
from .mulberry import Page as Geometry
from .oregano_answer import decide
from .oregano_field import Law


class Crops(Geometry):
    """Retain the same verified crop coordinates without loading the unrelated counter."""

    def __post_init__(self):
        n = len(self.ids)
        check(n == len(self.costs) and self.ids.ndim == self.costs.ndim == 1)
        check(self.ids.dtype.kind in "iu" and self.costs.dtype.kind in "iu")
        check(np.all(self.ids[1:] >= self.ids[:-1]) and (self.ids >= 0).all())
        check((self.costs >= -1).all() and (self.costs <= 256).all() and len(self.windows) <= 16)
        check(all(0 <= a < b <= n for a, b in self.windows))
        self.legal = np.r_[True, self.ids[1:] != self.ids[:-1], True] if n else np.ones(1, bool)
        self.ptr = np.r_[0, np.cumsum(self.costs.clip(0), dtype="i8")]


PRIORS = ("rank", "parent")
FORMS = ("complete", "single", "first", "last", "parent")


def normalize(x):
    check(x.ndim == 1 and (x >= 0.0).all() and np.isfinite(x).all())
    total = x.sum()
    return x / total if total > 0 else x


def odds(x):
    x = np.clip(x, 1e-6, 1.0 - 1e-6)
    return x / (1.0 - x)


def older(e):
    index = {}
    for unit, p in zip(e.unit, e.ps[:, 0, 0], strict=True):
        index[unit] = max(index.get(unit, 0.0), float(p))
    y = np.zeros(len(e.ids))
    for unit, w in zip(index, normalize(odds(np.array(list(index.values())))), strict=True):
        value = 0.5 * w / len(unit)
        for a, b in unit:
            y[a] += value
            y[b - 1] += value
    return y


def single(law, d):
    ptr = law.ptr
    valid = np.diff(ptr) > 0
    witnesses = np.column_stack([ptr[:-1], ptr[1:], ptr[:-1]])[valid]
    space = Space(law.words, law.mask, ptr, np.cumsum(np.r_[0, valid], dtype="i"), witnesses)
    t = space.solve(law.scores[:, :2], law.bias, limit=law.limit, single=True)
    check(
        np.allclose(
            t.probabilities[:, 1], d.prob[:, 1] / d.prob[:, :2].sum(1), rtol=0.0, atol=1e-10
        )
    )
    return t


def priors(p, entries):
    for e in entries:
        check((e.shard, e.j, e.question) == (p.shard, p.j, p.s["question"]))
        check(np.array_equal(e.ids, p.ids) and np.array_equal(e.bits, p.bits))
        check(
            np.array_equal(p.info["data"][:, :2], e.src[:, 3:5])
            and np.array_equal(p.chosen, e.src[:, 0])
        )
    check(np.array_equal(entries[0].src, entries[1].src))
    valid = p.info["data"][:, 2] > 0
    alt = np.stack([e.pc[:, 0, 0].astype("d") for e in entries]).mean(0)
    weights = np.stack(
        [normalize(valid / np.arange(1, len(valid) + 1)), normalize(valid * odds(alt))]
    )
    proposal = normalize((older(entries[0]) + older(entries[1])) * 0.5)
    return weights, proposal


def support(n, parent, weight):
    x = np.zeros(n)
    for (a, b), w in zip(parent, weight, strict=True):
        if w and b > a:
            x[a:b] += w / (b - a)
    return normalize(x)


def project(position, cost, n):
    return np.bincount(position, weights=cost, minlength=n) if len(position) else np.zeros(n)


@dataclass
class Rewards:
    law: Law
    unit: tuple
    priors: np.ndarray
    logz: np.ndarray
    logone: np.ndarray
    gradient: np.ndarray
    maps: dict

    @classmethod
    def load(cls, source, p, initial):
        law = Law.from_reader(source, p)
        d = law.solve()
        law.check(d)
        answer = decide(law, d, len(source.windows))[0].unit
        first = single(law, d)
        by_crop, previous = initial
        counts = np.diff(law.ptr)
        output = []
        maps = {}
        n = len(p.ids)
        parent = np.column_stack([p.a[p.chosen], p.b[p.chosen]])
        for name, w in zip(PRIORS, by_crop, strict=True):
            z = np.repeat(w, counts)
            side = support(n, parent, w)
            full = project(law.position, z * d.mean.sum(1) * 0.5, n)
            check(abs(full.sum() - w @ (1.0 - d.prob[:, 0])) < 1e-10)
            output.append(full)
            for tag, v in (
                ("complete", full),
                ("single", project(law.position, z * first.marginals.sum(1) * 0.5, n)),
                ("first", project(law.position, z * d.grad[:, 0], n)),
                ("last", project(law.position, z * d.grad[:, 1], n)),
            ):
                a = name + "_" + tag
                maps[a] = normalize(v)
                maps[a + "_mixed"] = 0.8 * maps[a] + 0.2 * side
            maps[name + "_parent"] = side
        maps["earlier"] = previous
        return cls(law, answer, by_crop, d.logz, first.logz, np.stack(output), maps)

    def evaluate(self, runs):
        # Runs of all widths are pooled. Repeated screens receive identical scores.
        u, v = np.unique(runs.reshape(-1, 6), axis=0, return_inverse=True)
        z = self.law.visibility(u.reshape(-1, 3, 2))
        whole = z[:, :, 1:].sum(2) * np.exp(-self.logz)
        single = z[:, :, 1] * np.exp(-self.logone)
        c = np.cumsum(np.pad(self.gradient, ((0, 0), (1, 0))), axis=1)
        w = u.reshape(-1, 3, 2).clip(0)
        upper = (c[:, w[:, :, 1]] - c[:, w[:, :, 0]]).sum(2)
        scores = np.stack([self.priors @ whole.T, self.priors @ single.T, upper])
        check(
            np.isfinite(scores).all() and (scores >= -1e-10).all() and (scores <= 1 + 1e-10).all()
        )
        check((scores[0] <= scores[2] + 1e-10).all())
        return scores[:, :, v].reshape(3, 2, len(runs), 3)
