"""Features at the end of a paid prefix and offline changes in human or teacher scores."""

from dataclasses import dataclass

import numpy as np

from .beacon import full_fees, locate, observation
from .beacon_field import POWERS, predictors
from .rank_forecast import opening
from .snell import require

PREMIUM = ((0, 0), (2, 8), (2, 32), (8, 8), (8, 32))
OUTCOMES = ("human", "protect", "teacher")
NAMES = (
    *(mode + "_" + out for mode in ("option", "immediate", "terminal") for out in OUTCOMES),
    "current",
    "remaining",
    "inside",
)
SPLIT = tuple(k for k in NAMES if k.startswith("option_") or k in ("current", "remaining"))
KEYS = tuple((name, level) for name in NAMES for level in range(len(PREMIUM)))


def bound(level):
    return float(1 + sum(PREMIUM[level]))


def order_masks(order):
    require(
        order.ndim == 2
        and order.shape[1] == 8
        and order.dtype.kind in "iu"
        and np.all(np.sort(order, axis=1) == np.arange(8)),
        "Expected eight distinct locations",
    )
    bits = np.bitwise_or.accumulate(POWERS[order], axis=1)
    return np.column_stack((np.zeros(len(bits)), bits)).astype(np.uint8)


class Inputs:
    """Every path uses the same cheap information and reads only the prefix passed by its caller."""

    def __init__(self, y):
        self.y = observation(y)
        self.n = len(y["question"])
        self.rank = opening(y)
        self.pick = locate(y)
        self.mask = order_masks(self.rank)
        self.rows = np.arange(self.n)
        self.fees = full_fees(self.y)
        self.p = y["prior"].astype(float)
        self.fast = self.p + 2 * y["head"][:, :, 2]
        self.head = y["head"]
        states = self.head[self.rows[:, None], self.rank, 2:]
        full = predictors(self.y)[1]
        self.common = np.ascontiguousarray(
            np.column_stack(
                (
                    full,
                    self.pick,
                    self.rank[:, :3],
                    states[:, 0],
                    states[:, 1],
                    np.take_along_axis(self.p, self.rank, axis=1)[:, :3],
                    self.pick == self.rank[:, 0],
                    self.pick == 0,
                )
            ),
            dtype=np.float32,
        )

    def at(self, i, path):
        require(
            i.ndim == 1
            and i.dtype.kind in "iu"
            and path.ndim == 3
            and path.shape[0] == len(i)
            and path.shape[2] == 7
            and 0 <= path.shape[1] <= 7
            and len(i) > 0
            and i.min() >= 0
            and i.max() < self.n
            and np.isfinite(path).all(),
            "Bad paid prefix",
        )
        k = path.shape[1]
        if k == 0:
            return self.common[i]
        j = self.rank[i, :k]
        require(np.array_equal(self.fees[i[:, None], j], path[:, :, 6]), "Modified fee")
        r = np.arange(len(i))
        z = path[:, :, 2].astype(float) - 0.5 * path[:, :, 3].astype(float)
        strength = self.p[i[:, None], j] + 1.5 * z
        peak = strength.max(1)
        best = np.argmin(np.where(strength == peak[:, None], j, 8), axis=1)
        a = j[r, best]
        incumbent = path[r, best]
        starts = self.y["starts"][i, a]
        ends = self.y["ends"][i, a]
        x = incumbent[:, 0]
        u = incumbent[:, 1]
        partner = self.rank[i, k]
        rem = self.rank[i, k:]
        extra = np.column_stack(
            (
                k * np.ones(len(i)),
                j[:, 0],
                a,
                best,
                a == self.pick[i],
                a == j[:, 0],
                z[r, best],
                peak,
                peak - self.p[i, partner],
                peak - self.p[i[:, None], rem].max(1),
                self.fast[i, a],
                self.fast[i, a] - self.fast[i, partner],
                self.p[i, a],
                self.p[i, partner],
                partner,
                self.p[i[:, None], rem].max(1),
                self.fast[i, partner],
                self.head[i, partner, 2:],
                self.head[i, a, 2:],
                z.mean(1),
                z.max(1),
                strength.mean(1),
                peak - strength.min(1),
                strength[:, 0],
                peak - strength[:, 0],
                peak - np.partition(strength, k - 2, axis=1)[:, k - 2]
                if k >= 2
                else np.zeros(len(i)),
                incumbent,
                incumbent[:, 2] - self.head[i, a, 2],
                u - x,
                starts == x,
                ends == u,
                x - starts,
                u - ends,
                np.maximum(0, np.minimum(u, ends) - np.maximum(x, starts))
                / (np.maximum(u, ends) - np.minimum(x, starts)),
                path[:, 0, 2:6],
                path[:, -1, 2:6],
            )
        )
        require(np.isfinite(extra).all(), "Nonfinite paid features")
        return np.ascontiguousarray(np.column_stack((self.common[i], extra)), dtype=np.float32)

    def replay(self, raw):
        require(
            raw.shape == (self.n, 8, 7) and np.array_equal(self.fees, raw[:, :, 6]), "Bad archive"
        )
        records = raw[self.rows[:, None], self.rank]
        return tuple(self.at(self.rows, records[:, :k]) for k in range(8))


@dataclass(frozen=True)
class Grades:
    f: np.ndarray
    s: np.ndarray
    eq: np.ndarray
    late: np.ndarray
    hard: np.ndarray
    last: np.ndarray
    low: np.ndarray

    @classmethod
    def from_ledger(cls, inputs, ledger):
        require(inputs.n == ledger.n, "Unequal input and grade sizes")
        i = inputs.rows[:, None]
        j = inputs.mask
        site = ledger.addresses[:, [-1]]
        position = np.argsort(inputs.rank, axis=1)[i, site]
        return cls(
            ledger.f1[i, j],
            ledger.source[i, j].astype(float),
            ledger.equal[i, j].astype(float),
            ledger.flags[:, [2]],
            ledger.flags[:, [3]],
            site >= 3,
            position >= 3,
        )

    def scores(self, key, level):
        late, hard = PREMIUM[level]
        factor = 0.5 + late * self.late + hard * self.hard
        if key == "human":
            return factor * self.f + 0.5 * self.s
        if key == "protect":
            return -factor * np.maximum(self.f[:, [-1]] - self.f, 0) - 0.5 * np.maximum(
                self.s[:, [-1]] - self.s, 0
            )
        if key == "teacher":
            return self.eq * (1 + late * self.last + hard * self.low)
        raise ValueError("Unknown benefit measure")

    def labels(self, name, level):
        require((name, level) in KEYS, "Unknown model or premium")
        if name == "current":
            a, b = PREMIUM[level]
            return (0.5 + a * self.late + b * self.hard) * (1 - self.f[:, :-1]) + 0.5 * (
                1 - self.s[:, :-1]
            )
        if name == "remaining":
            return -self.scores("protect", level)[:, :-1]
        key = "protect" if name == "inside" else name.split("_")[1]
        r = self.scores(key, level)
        if name.startswith("terminal"):
            return (r[:, [-1]] - r[:, :-1]) / np.arange(8, 0, -1)
        return np.diff(r, axis=1)
