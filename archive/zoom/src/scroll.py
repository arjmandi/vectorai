"""Nested one-window displays with points, entire passages or user-supplied jumps."""

from dataclasses import dataclass

import numpy as np

from .native import extension
from .window_flow import ids


def engine():
    return extension("scroll")


def money(x):
    v = np.asarray(x)
    if v.size and (v.dtype.kind not in "ui" or np.max(v) > 2**63 - 1):
        raise ValueError("Check integer reward")
    return np.ascontiguousarray(v, dtype=np.int64)


@dataclass
class Scroll:
    start: np.ndarray
    credit: np.ndarray
    free: np.ndarray
    best: np.ndarray
    optimum: int
    states: np.ndarray
    events: np.ndarray
    table_bytes: int

    @classmethod
    def load(cls, info):
        return cls(**{k: int(v) if np.isscalar(v) else np.asarray(v) for k, v in info.items()})

    def spans(self, width, independent=False):
        first = self.free if independent else self.start
        return ids(np.column_stack((first, first + np.asarray(width))), 2)


def solve(n, width, observations, reward, dense=False):
    return Scroll.load(
        engine().observations(n, ids(width), ids(observations, 2), money(reward), dense)
    )


def signal(n, width, jumps, dense=False):
    """Integer first differences. Entries may share a start, in nondecreasing order."""
    return Scroll.load(engine().general(n, ids(width), [money(s) for s in jumps], dense))


def address_truth(boundaries, limit, groups, complete=False):
    """Each requirement earns once if at least one of its possible source locations fits."""
    p = ids(boundaries)
    if len(p) < 2 or p[0] != 0 or np.any(np.diff(p) <= 0) or not groups:
        raise ValueError("Expected paragraph boundaries and one or more requirements")
    charges = []
    for w in ids(limit):
        top = int(p[-1]) - w
        diff = {0: 0}
        for alternatives in groups:
            cover = []
            for j in sorted(alternatives):
                if not 0 <= j < len(p) - 1:
                    raise ValueError("Bad paragraph location")
                a, b = max(0, int(p[j + 1]) - w), min(top, int(p[j]))
                if a > b:
                    continue
                if cover and a <= cover[-1][1] + 1:
                    cover[-1][1] = max(b, cover[-1][1])
                else:
                    cover.append([a, b])
            for a, b in cover:
                diff[a] = diff.get(a, 0) + 1
                if b < top:
                    diff[b + 1] = diff.get(b + 1, 0) - 1
        table = np.asarray(sorted(diff.items()), np.int64)
        if complete:
            rate = (table[:, 1].cumsum() == len(groups)).astype(np.int64)
            table[:, 1] = np.diff(rate, prepend=0)
        charges.append(table)
    return signal(int(p[-1]), limit, charges)
