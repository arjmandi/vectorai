"""Anonymous finite comparisons for all pairs of opening and continuation prices."""

from dataclasses import dataclass

import numpy as np

from .beacon import require
from .beacon_field import POWERS
from .tilt import CLOCKS, GATES, PREMIUMS

F = 1 << 36
UNIT = 100 * F
PROFILES = tuple((c, u, v) for c in CLOCKS for u, v in PREMIUMS)
GATE = GATES[:-1]
MODES = ("direct", "monotone", "any", "keep")
FIELDS = ("start", "cut", "grade", "best", "front")
FULL = ((1 << np.arange(1, 9)) - 1).astype(np.uint8)


def groups(gates):
    """Smaller integer ranks enter first. A threshold cannot break equal scores."""
    return np.column_stack([np.unique(-r, return_inverse=True)[1] for r in gates]).astype(np.int32)


def charge(values):
    require(
        values.ndim == 2
        and values.shape[1] == 7
        and np.all(values >= 0)
        and np.isfinite(values).all(),
        "Expected seven nonnegative continuation scores",
    )
    support = np.minimum.accumulate(values, axis=1)
    cuts = np.unique(np.r_[0.0, support.ravel()])
    return np.column_stack(
        (np.full(len(values), len(cuts)), np.searchsorted(cuts, support))
    ).astype(np.int32)


def masks(order, score, w):
    require(
        order.shape == score.shape == w.shape == (len(order), 8)
        and np.isfinite(score).all()
        and (w > 0).all()
        and (np.sort(order, axis=1) == np.arange(8)).all(),
        "Wrong positions",
    )
    s = np.take_along_axis(score, order, axis=1)
    weight = np.take_along_axis(w, order, axis=1)
    best = np.empty_like(order, dtype=np.uint8)
    front = np.empty_like(best)
    i = np.arange(len(order))
    for k in range(1, 9):
        x = s[:, :k]
        y = weight[:, :k]
        dominated = ((x[:, :, None] > x[:, None, :]) & (y[:, :, None] >= y[:, None, :])).any(1)
        front[:, k - 1] = (~dominated) @ POWERS[:k]
        # Retrieval rank only breaks exact ties.
        top = np.where(x == x.max(1, keepdims=True), order[:, :k], 8).min(1)
        best[:, k - 1] = POWERS[(order[i, :k] == top[:, None]).argmax(1)]
    return best, front


@dataclass(frozen=True)
class Profile:
    start: np.ndarray
    cut: np.ndarray
    grade: np.ndarray
    best: np.ndarray
    front: np.ndarray

    @property
    def n(self):
        return len(self.grade)

    @property
    def width(self):
        return int(self.cut[0, 0])

    def sorted(self):
        return np.argsort(self.start.T, axis=1, kind="stable").astype(np.int32)

    def verify(self):
        n = self.n
        require(
            0 < n <= 8192
            and self.start.shape == (n, len(GATE))
            and self.cut.shape == self.best.shape == self.front.shape == (n, 8)
            and self.grade.shape == (n, 9, 4)
            and self.start.dtype == self.cut.dtype == np.int32
            and self.grade.dtype == np.int64
            and self.best.dtype == self.front.dtype == np.uint8,
            "Malformed price profile",
        )
        require(
            all(np.array_equal(np.unique(r), np.arange(r.max() + 1)) for r in self.start.T)
            and self.width > 0
            and self.width <= 7 * n + 1
            and np.all(self.cut[:, 0] == self.width)
            and np.min(self.cut) >= 0
            and (np.diff(self.cut, axis=1) <= 0).all()
            and np.array_equal(np.unique(self.cut[self.cut > 0]), np.arange(1, self.width + 1)),
            "Noncanonical thresholds",
        )
        require(
            np.isin(self.best, POWERS).all()
            and np.all((self.best & self.front) == self.best)
            and np.all((self.front & FULL) == self.front),
            "Wrong action masks",
        )
        f = self.grade[:, :, 0]
        require(
            self.grade.min() >= -F
            and self.grade.max() <= F
            and np.isin(self.grade[:, :, 1], [-F, 0, F]).all()
            and all(
                np.all((v == 0).all(1) | (v == f).all(1)) for v in self.grade.transpose(2, 0, 1)[2:]
            ),
            "Invalid grade increments",
        )
        idx = np.argmax(self.best[:, -1, None] == POWERS, axis=1)
        require(not self.grade[np.arange(n), idx + 1].any(), "Missing reference winner")
        return self

    def eligible(self, mode):
        require(mode in MODES, "Unknown terminal class")
        paid = (
            self.best
            if mode == "direct"
            else self.front
            if mode == "monotone"
            else np.broadcast_to(FULL, (self.n, 8))
        )
        return paid.astype(np.uint16) * 2 + int(mode == "keep")

    def design(self, gate, opening, fee):
        require(
            type(gate) is int
            and 0 <= gate < len(GATE)
            and type(opening) is int
            and 0 <= opening <= int(self.start[:, gate].max()) + 1
            and type(fee) is int
            and 0 <= fee < self.width,
            "Threshold out of range",
        )
        active = self.start[:, gate] < opening
        return np.where(active, (self.cut > fee).sum(1), 0)

    def column(self, mode, gate, opening, fee, choice):
        depth = self.design(gate, opening, fee)
        i = np.arange(self.n)
        a = np.asarray(choice)
        require(
            a.shape == (self.n,) and a.dtype.kind in "iu" and a.min() >= 0 and a.max() <= 8,
            "Bad return records",
        )
        options = np.where(depth == 0, 1, self.eligible(mode)[i, depth - 1])
        require(((1 << a.astype(int)) & options > 0).all(), "Ineligible final choice")
        sums = self.grade[i, a].sum(0).tolist()
        return [int(depth.sum()) * UNIT, *[-100 * v for v in sums]]

    def inventory(self):
        levels = 1 + self.start.max(0).astype(np.int64)
        return dict(
            n=self.n,
            width=self.width,
            **{k: int(t) + 1 for k, t in zip(GATE, levels, strict=True)},
            pairs=int((levels + 1).sum() * self.width),
            direct=int(self.best.size),
            candidates=sum(int(t).bit_count() for t in self.front.ravel()),
        )


def read(path):
    with np.load(path, allow_pickle=False) as store:
        require(set(store) == set(FIELDS) | {"counts"}, "Unexpected data")
        counts = store["counts"].tolist()
        require(
            len(counts) == 4
            and counts[0] == counts[1]
            and all(type(t) is int and 0 < t <= counts[0] for t in counts),
            "Wrong denominators",
        )
        arrays = [store[k] for k in FIELDS]
    require(all(len(t) == len(PROFILES) for t in arrays), "Missing family")
    profiles = [Profile(*row).verify() for row in zip(*arrays, strict=True)]
    require(
        all(t.n == counts[0] for t in profiles)
        and all(
            t.grade[:, 0].sum(0).tolist() == profiles[0].grade[:, 0].sum(0).tolist()
            for t in profiles
        ),
        "Incompatible free outcomes",
    )
    return profiles, counts
