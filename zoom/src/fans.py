"""Nested reductions of a question for the compact word memory.

Only the original question participates in grouping. Document dependence enters
through a support function, its optional scalar calibration and the read policy.
"""

from dataclasses import dataclass

import numpy as np

from .gauge import K
from .last_live import Affine, best
from .native import extension
from .vertex_data import D, N
from .vertex_support import Index

WIDTHS = (4, 8, 12, 16, 24)
CUTS = (0.015, 0.035, 0.06, 0.10)
MODES = ("first", "ordered", "tail", "pool", "inflated", "representative", "radius")
TYPES = {"pool": 0, "radius": 0, "inflated": 1, "representative": 2}
CALIBRATION = 96


def length(x):
    return np.sqrt(np.einsum("...i,...i->...", x, x, dtype=np.float64))


def tree(x):
    if x.shape != (N, D) or x.dtype != np.float32 or not x.flags.c_contiguous:
        raise ValueError("Check question")
    a = x.astype(float)
    return extension("fans").Tree(a @ a.T)


@dataclass(frozen=True)
class Rule:
    kind: str
    width: int
    cut: float = np.inf

    def __post_init__(self):
        if self.kind == "full":
            if self.width != N or self.cut != np.inf:
                raise ValueError("Check full scoring plan")
        elif (
            self.kind not in MODES
            or self.width not in WIDTHS
            or (self.cut != np.inf and (self.kind not in TYPES or self.cut not in CUTS))
        ):
            raise ValueError("Unknown reduction")

    @property
    def key(self):
        if self.kind == "full":
            return "full"
        if np.isfinite(self.cut):
            return f"{self.kind}_{self.width}_cap{round(1000 * self.cut)}"
        return f"{self.kind}_{self.width}"

    def reduce(self, q, built=None):
        k = self.width
        if self.kind == "full":
            return q, 0.0
        if self.kind == "first":
            return q[:k] * (N / k), 0.0
        if self.kind == "ordered":
            starts = (np.arange(k) * N) // k
            return np.add.reduceat(q, starts, axis=0, dtype=np.float64).astype("f"), 0.0
        if self.kind == "tail":
            out = q[:k].copy()
            out[-1] = q[k - 1 :].sum(axis=0, dtype=np.float64)
            return out, 0.0
        if built is None:
            built = tree(q)
        return built.reduced(q, k, TYPES[self.kind], self.cut)


FULL = Rule("full", N)
POOL = Rule("pool", 8)
RULES = (
    FULL,
    *(Rule(mode, w) for mode in MODES for w in WIDTHS),
    *(Rule(mode, 4, cut) for mode in TYPES for cut in CUTS),
)
NAMES = {r.key: r for r in RULES}


def ball_upper(dots, mass, value, radius):
    """Sum of supports allowed by one observed direction and a zero-centered ball."""
    if (
        dots.ndim != 1
        or dots.shape != mass.shape
        or value.ndim != 1
        or radius.shape != value.shape
        or not len(dots)
        or not len(value)
        or np.any(radius < 0)
        or np.any(mass <= 0)
        or np.any(np.abs(value) > radius + 1e-7)
        or np.any(np.abs(dots) > 1 + 1e-7)
        or any(not np.isfinite(v).all() for v in (dots, mass, value, radius))
    ):
        raise ValueError("Inconsistent observation")
    h = np.minimum(radius, np.maximum(-radius, value.astype(float)))
    other = np.sqrt(np.maximum(0, (radius - h) * (radius + h)))
    out = np.zeros(len(value), float)
    for a, size in zip(np.clip(dots, -1.0, 1.0), mass, strict=True):
        bound = a * h + np.sqrt(max(0.0, 1 - a * a)) * other
        out += size * np.where(a * radius <= h, radius, bound)
    return out


def bounds(q, assignment, supports, radii):
    """Return lower and one-observation-per-group upper sums. Diagnostics in fp64."""
    if (
        q.ndim != 2
        or len(q) != len(assignment)
        or assignment.ndim != 1
        or assignment.dtype.kind not in "iu"
        or not len(q)
        or supports.ndim != 2
        or supports.shape[1] != len(radii)
        or not np.array_equal(np.unique(assignment), np.arange(len(supports)))
        or not np.isfinite(q).all()
        or not np.isfinite(supports).all()
        or not np.isfinite(radii).all()
        or np.any(radii < 0)
    ):
        raise ValueError("Bad support observations")
    result = np.zeros(len(radii))
    for k, v in enumerate(supports):
        X = q[assignment == k].astype(float)
        norms = length(X)
        if np.any(norms == 0):
            raise ValueError("Use directions of positive length")
        u = X.sum(0)
        size = float(length(u))
        if size < 1e-12:
            if np.max(np.abs(v)) > 1.0e-7:
                raise ValueError("Nonzero support on a null vector")
            result += radii * norms.sum()
        elif len(X) == 1:
            if np.any(np.abs(v) > size * radii + 1.0e-7):
                raise ValueError("Singleton outside ball")
            result += v
        else:
            result += ball_upper((X @ u) / (norms * size), norms, v / size, radii)
    return supports.sum(axis=0) / len(q), result / len(q)


def fit_radius(x, gap):
    if (
        x.ndim != 1
        or gap.ndim != 2
        or len(gap) != len(x)
        or not len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(gap).all()
        or np.min(x) < 0
        or np.min(gap) < -2.0e-5
    ):
        raise ValueError("Invalid training gaps")
    d = x @ x
    if d == 0:
        return np.zeros(gap.shape[1], float)
    return np.maximum(0.0, x @ gap / d)


class Book(Affine):
    def __init__(self, record):
        super().__init__(record)
        r = record.index
        if not isinstance(r, Index) or r.axis is not None or len(r.bumps):
            raise ValueError("Requires the word-only packet")
        v = len(r.table)
        self.types = v
        self.entries = len(r.g)
        ptr = np.r_[0, np.bincount(r.v, minlength=v).cumsum()].astype("i")
        self.table = r.table if r.extra is None else np.vstack([r.table, r.extra])
        self.backend = extension("fans").Support(self.groups, ptr, r.g, r.extra is not None)
        self.radius = None
        self.size += self.table.nbytes + self.backend.bytes()

    def support(self, q):
        return self.backend.value(q @ self.table.T)[0] / N

    def fit(self, calibration):
        gap = np.empty((len(calibration), self.groups))
        x = np.empty(len(calibration))
        for i, q in enumerate(calibration):
            v, x[i] = POOL.reduce(q)
            gap[i] = self.support(q) - self.support(v)
        self.radius = fit_radius(x, gap)
        return self.radius

    def read(self, q, plan):
        v, x = plan.reduce(q)
        y = self.support(v) + self.affine(q)
        if plan.kind == "radius":
            if self.radius is None:
                raise ValueError("Unfitted radius")
            y += x * self.radius
        return y, len(v), x

    def profile(self, q, plan):
        v, x = plan.reduce(q)
        values, a, b = self.backend.count(v @ self.table.T)
        y = values / N + self.affine(q)
        if plan.kind == "radius":
            y += x * self.radius
        return y, dict(width=len(v), gap=x, dots=len(v) * len(self.table), opened=a, edges=b)


@dataclass(frozen=True)
class Gate:
    count: int = 0
    units: int = -1
    cap: int = 512

    def __post_init__(self):
        if (self.count and (self.count < K or self.units != -1 or self.count > self.cap)) or (
            not self.count and (self.units < 0 or self.cap < K)
        ):
            raise ValueError("Specify a count or a nonnegative threshold")

    @property
    def key(self):
        return f"fixed{self.count}" if self.count else f"margin{self.units}"

    def choose(self, y):
        if self.count:
            return best(y, min(self.count, len(y)))
        high = best(y, K)
        price = y[high[-1]] - (self.units / 4096) * float(y.std())
        qualifying = np.flatnonzero(y >= price)
        if len(qualifying) > self.cap:
            return best(y, self.cap)
        return qualifying.astype("i")


def lookup(book, teacher, q, rule, gate):
    y, width, loss = book.read(q, rule)
    idx = gate.choose(y)
    scores = teacher.prepare(q).read(idx)
    order = np.lexsort((idx, -scores))[:K]
    return idx[order], scores[order], width, loss, len(idx)
