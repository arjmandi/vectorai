"""Exact legal sets in one observed crop, with a separate outside alternative per crop."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .native import extension
from .oregano import CAP, SIZE, K


@dataclass
class Distribution:
    logz: np.ndarray
    prob: np.ndarray
    best: np.ndarray
    path: np.ndarray
    separate: np.ndarray
    independent: np.ndarray
    grad: np.ndarray
    mean: np.ndarray


@dataclass
class Law:
    position: np.ndarray
    words: np.ndarray
    mask: np.ndarray
    ptr: np.ndarray
    scores: np.ndarray
    bias: np.ndarray
    limit: int = CAP

    @classmethod
    def from_reader(cls, page, record):
        info = record.info
        data = info["data"]
        n = len(data)
        check(info["null"].shape == (n, SIZE) and info["score"].shape == (len(info["sizes"]), 4))
        left = data[:, 0]
        counts = np.diff(info["ptr"])
        check(np.array_equal(counts, data[:, 1] - left) and counts.sum() == len(info["sizes"]))
        full = np.arange(counts.sum(), dtype="i") + np.repeat(left - info["ptr"][:-1], counts)
        on = info["sizes"] > 0
        pos = full[on]
        check(np.array_equal(page.costs[full], info["sizes"]))
        ptr = np.cumsum(np.r_[0, on], dtype="i")[info["ptr"]]
        active = np.repeat(np.arange(n, dtype="i"), np.diff(ptr))
        mask = np.column_stack([page.legal[pos], page.legal[pos + 1]])
        d = info["score"][on].astype("d") - info["null"][active, :4]
        d = d.clip(-12.0, 4.0)
        d[:, 2:] *= 0.5
        b = (info["null"][:, 4:].astype("d") - info["null"][:, 4:5]).clip(-5.0, 5.0)
        return cls(pos.astype("i"), page.costs[pos].astype("i"), mask, ptr, d, b)

    def inputs(self):
        return self.words, self.mask, self.ptr, self.scores, self.bias, self.limit

    def solve(self):
        return Distribution(*extension("oregano").apply(*self.inputs()))

    def visibility(self, runs):
        return extension("oregano").screens(*self.inputs(), self.position, runs)

    def check(self, d):
        expected = d.prob @ np.arange(K + 1)
        p = 1.0 - d.prob[:, 0]
        check(np.all(np.isfinite(d.logz)) and np.all(d.logz >= 0))
        check((d.prob >= 0).all() and (d.prob <= 1.0 + 1e-12).all())
        check((np.isfinite(d.best) == np.isfinite(d.separate)).all())
        check((np.isfinite(d.best) == (d.prob > 0)).all())
        check((np.exp(d.best - d.logz[:, None]) <= d.prob + 1e-12).all())
        at = np.flatnonzero(np.diff(self.ptr) > 0)
        err = float(np.abs(d.prob.sum(1) - 1.0).max(initial=0.0))
        for values in (d.grad, d.mean):
            check((values >= 0).all() and (values <= 1.0 + 1e-11).all())
            check(
                (values[:, :2][~self.mask] == 0.0).all()
                and (values[:, 2:][~self.mask] == 0.0).all()
            )
            total = np.zeros((len(p), 4))
            if len(at):
                total[at] = np.add.reduceat(values, self.ptr[at], axis=0)
            if values is d.grad:
                aim = np.column_stack((p, p, expected - p, expected - p))
            else:
                first = d.prob[:, 1:] @ (1.0 / np.arange(1, K + 1))
                aim = np.column_stack((first, first, p - first, p - first))
            err = max(err, float(np.abs(aim - total).max(initial=0.0)))
        check(err < 1e-10)
        return err

    def score(self, witness, chosen):
        """Check endpoints from the original observations, without using the DP score."""
        k = len(chosen)
        a, b = np.asarray(chosen).T
        u, v = self.ptr[witness : witness + 2]
        check(1 <= k <= K and u <= a[0] and b[-1] < v and np.all(a <= b) and np.all(b[:-1] < a[1:]))
        check(self.mask[a, 0].all() and self.mask[b, 1].all())
        check(all(self.words[x : y + 1].sum() <= self.limit for x, y in chosen))
        unit = tuple(
            (int(x), int(y) + 1) for x, y in zip(self.position[a], self.position[b], strict=True)
        )
        exterior = self.scores[a[0], 0] + self.scores[b[-1], 1]
        inside = self.scores[a[1:], 2].sum() + self.scores[b[:-1], 3].sum()
        return unit, exterior + inside + self.bias[witness, k], exterior + inside / max(k - 1, 1)

    def constant(self):
        # The independent loss rewards selecting a positive boundary with log
        # odds d compared with null. Its softmax normalizers vary by witness.
        g = np.exp(self.scores) * np.tile(self.mask, (1, 2))
        sums = np.zeros((len(self.bias), 4))
        at = np.flatnonzero(np.diff(self.ptr) > 0)
        if len(at):
            sums[at] = np.add.reduceat(g, self.ptr[at], axis=0)
        count = np.log(np.exp(self.bias).sum(1))
        empty = -(np.log1p(sums).mean(1) + count) * 0.5
        return count, empty
