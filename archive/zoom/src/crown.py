"""Query the triangular envelope. Return the price menu and one possible extra winner."""

from dataclasses import dataclass

import numpy as np

from .census import Panel
from .native import extension


def forecasts(n):
    w = [(f"count{i}", np.eye(4)[i]) for i in range(1, min(n + 1, 4))]
    if n >= 3:
        w.extend(
            [
                ("equal", np.array([0.0, 1.0, 1.0, 1.0]) / 3),
                ("few", np.array([0.01, 0.70, 0.24, 0.05])),
                ("many", np.array([0.01, 0.05, 0.24, 0.70])),
            ]
        )
    return w


@dataclass
class Answers:
    data: dict
    minimum: float
    winners: list

    def panel(self, k, skip=True):
        prior = self.winners[k]
        pos = self.data["spans"]
        cond = self.data["conditional"]
        if not (skip and prior["bypass"]):
            i, stop = prior["i"], prior["stop"]
            if not np.any((pos[:, 0] == i) & (pos[:, 1] == stop)):
                idx = np.searchsorted(pos[:, 1] - pos[:, 0], stop - i)
                while idx < len(pos) and pos[idx, 1] - pos[idx, 0] == stop - i and pos[idx, 0] < i:
                    idx += 1
                pos = np.insert(pos, idx, [i, stop], axis=0)
                cond = np.insert(cond, idx, prior["conditional"], axis=0)
        return Panel(pos, cond, self.data["logz"], self.minimum, 0.0, self.minimum, {})

    def select(self, k, price):
        return self.panel(k).select(self.winners[k]["prior"], price)


def solve(scores, priors=None, minimum=0.2, keep=True, maximum=4000000):
    s = np.ascontiguousarray(scores, "d")
    if priors is None:
        priors = np.array([v for _, v in forecasts(len(s))])
    values = extension("crown").table(s, np.ascontiguousarray(priors, "d"), minimum, keep, maximum)
    return Answers(values, minimum, values.pop("winners"))


def exact(entries, columns, inc):
    arrays = []
    for ar in (entries, columns, inc):
        a = np.asarray(ar, dtype=object)
        if any(not isinstance(x, (int, np.integer)) or not 0 <= x < 1 << 60 for x in a.flat):
            raise ValueError("Integer coordinates must be nonnegative and below 2^60")
        arrays.append(np.ascontiguousarray(a, np.uint64))
    return extension("crown").exact(*arrays)
