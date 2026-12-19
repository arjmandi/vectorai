"""Independent presentation ceilings from complete evidence addresses."""

from dataclasses import dataclass
from operator import index

import numpy as np

from .scroll import money


@dataclass
class Burden:
    reserve: np.ndarray
    jumps: np.ndarray
    minimum: np.ndarray
    maximum: int

    def scores(self, budget):
        w = money(budget)
        return tuple(np.sum(v[1:, :, None] <= w, axis=0) for v in (self.reserve, self.jumps))


def requirements(boundaries, alternatives, fees, max_runs):
    """Minimum effective cost for each *at least* count, including duplicate locations."""
    b = money(boundaries)
    fee = money(fees)
    k = index(max_runs)
    if (
        b.ndim != 1
        or len(b) < 2
        or b[0] != 0
        or np.any(b[1:] <= b[:-1])
        or fee.ndim != 1
        or np.any(fee < 0)
        or not 1 <= k <= 10000
        or not 1 <= len(alternatives) <= 32
    ):
        raise ValueError("Check boundaries, fees or goals")
    cover = {}
    for i, group in enumerate(alternatives):
        for j in group:
            j = index(j)
            if not 0 <= j < len(b) - 1:
                raise ValueError("Check target location")
            cover[j] = cover.get(j, 0) | (1 << i)
    if len(cover) > 16:
        raise ValueError("This diagnostic enumerates at most 16 distinct locations")
    count = len(alternatives) + 1
    big = np.iinfo(np.int64).max
    if int(b[-1]) >= big:
        raise ValueError("Leave a sentinel for infeasibility")
    reserve = np.full((count, k), big, np.int64)
    jumps = np.full((count, len(fee)), big, np.int64)
    minimum = np.full(count, big, np.int64)
    reserve[0] = 0
    jumps[0] = 0
    minimum[0] = 0
    ids = sorted(cover)
    maximum = 0
    for bits in range(1, 1 << len(ids)):
        subset = 0
        positions = []
        for i, j in enumerate(ids):
            if bits >> i & 1:
                positions.append(j)
                subset |= cover[j]
        s = subset.bit_count()
        maximum = max(maximum, s)
        m = len(positions)
        x = np.asarray(positions)
        words = (b[x + 1] - b[x]).sum()
        gaps = np.sort(b[x[1:]] - b[x[:-1] + 1])
        lengths = words + np.r_[0, np.cumsum(gaps)][np.maximum(0, m - np.arange(1, k + 1))]
        costs = words + np.minimum(gaps[:, None], fee).sum(0)
        reserve[s] = np.minimum(reserve[s], lengths)
        jumps[s] = np.minimum(jumps[s], costs)
        minimum[s] = min(minimum[s], m)
    for table in (reserve, jumps, minimum):
        table[:] = np.minimum.accumulate(table[::-1], axis=0)[::-1]
    return Burden(reserve, jumps, minimum, maximum)
