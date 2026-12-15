"""Trace top-k membership over a prescribed time grid by proving entire runs at a time."""

from dataclasses import dataclass

import numpy as np

from .native import extension


@dataclass
class Runs:
    start: np.ndarray
    sets: np.ndarray
    count: int

    def __post_init__(self):
        if not (
            self.start.ndim == 1
            and len(self.start) > 0
            and self.sets.ndim == 2
            and self.sets.shape[1] > 0
            and len(self.start) == len(self.sets)
            and self.start.dtype.kind in "iu"
            and self.sets.dtype.kind in "iu"
            and self.start[0] == 0
            and self.start[-1] < self.count
            and np.all(self.start[1:] > self.start[:-1])
            and np.all(self.sets[:, 1:] > self.sets[:, :-1])
            and self.sets.min() >= 0
            and np.any(self.sets[1:] != self.sets[:-1], 1).all()
        ):
            raise ValueError("Check run boundaries and sets")

    def get(self, indices):
        i = np.asarray(indices)
        if i.dtype.kind not in "iu" or np.any((i < 0) | (i >= self.count)):
            raise ValueError("Index outside the observed path")
        return self.sets[np.searchsorted(self.start, indices, side="right") - 1]

    @property
    def size(self):
        return self.start.nbytes + self.sets.nbytes

    @property
    def lengths(self):
        return np.diff(np.r_[self.start, self.count])

    def subset(self, factor):
        if factor < 1 or type(factor) is not int or (self.count - 1) % factor:
            raise ValueError("Use a coarser divisor")
        head = (self.start.astype(np.int64) + factor - 1) // factor
        use = np.r_[head[1:] != head[:-1], True]
        a, b = head[use], self.sets[use]
        alive = np.r_[True, np.any(b[1:] != b[:-1], 1)]
        return Runs(a[alive].astype("i"), b[alive], 1 + (self.count - 1) // factor)


class Writer:
    def __init__(self):
        self.begins = []
        self.ids = []
        self.n = 0
        self.last = None

    def add(self, rows):
        if not len(rows):
            raise ValueError("Empty observations")
        changes = np.r_[
            self.n == 0 or np.any(rows[0] != self.last), np.any(rows[1:] != rows[:-1], 1)
        ]
        self.begins.append(np.flatnonzero(changes) + self.n)
        self.ids.append(rows[changes])
        self.last = rows[-1].copy()
        self.n += len(rows)

    def finish(self):
        return Runs(np.concatenate(self.begins).astype("i"), np.concatenate(self.ids), self.n)


def seeds(steps, scale):
    if type(steps) is not int or not 1 <= steps <= 2**21 or scale not in (0, 1, 2, 4, 8):
        raise ValueError("Invalid scale or interval count")
    if scale == 0:
        return np.array([0, steps], "i")
    # Use a fixed common set of powers of two, subdivided evenly at each octave.
    knots = np.r_[
        np.arange(scale) / scale,
        *[(1 + np.arange(scale) / scale) * (2**p) for p in range(8)],
        256.0,
    ]
    return np.unique(np.rint(knots * steps / 256.0).astype("i"))


class Family:
    def __init__(self, z, r):
        self.z = np.ascontiguousarray(z, "d")
        self.r = np.ascontiguousarray(r, "d")
        if (
            self.z.ndim != 2
            or not self.z.size
            or self.r.shape != (self.z.shape[1],)
            or not np.isfinite(self.r).all()
            or self.r.min() < 0
            or self.r.max() > 1.0 + 1e-10
        ):
            raise ValueError("Check scaled spectral table")
        self.n, self.d = self.z.shape
        self.radius = 0.0
        for j in range(0, self.n, 16384):
            a = self.z[j : j + 16384]
            sq = np.einsum("ij,ij->i", a, a)
            if not np.isfinite(sq).all():
                raise ValueError("Check data")
            self.radius = max(self.radius, float(sq.max()) ** 0.5)
        self.radius *= 1 + 1e-12
        self.kernel = extension("spectral_path")
        self.duplicates = self.kernel.copies(self.z)

    def canonical(self, x):
        if len(self.duplicates):
            later, first = self.duplicates.T
            x[:, later] = x[:, first]
        return x

    def check(self, q, k):
        v = np.asarray(q, "d")
        if (
            v.shape != (self.d,)
            or not np.isfinite(v).all()
            or np.linalg.norm(v) > 2.0
            or type(k) is not int
            or not 1 <= k <= min(2048, self.n)
        ):
            raise ValueError("Check query and number of leaders")
        return v

    def directions(self, q, times, velocity=False):
        y = q * np.exp(-np.asarray(times, "d")[:, None] * self.r[None, :])
        return np.concatenate([y, -self.r * y]) if velocity else y

    def exact(self, q, k, times):
        v = self.check(q, k)
        t = np.asarray(times, "d")
        if t.ndim != 1 or not t.size or not np.isfinite(t).all() or t.min() < 0:
            raise ValueError("Check query times")
        score = self.directions(v, t) @ self.z.T
        return self.kernel.sets(self.canonical(score), k)

    def path(self, q, k, steps, kind="cubic", scale=1, horizon=256.0, slack=2e-12):
        v = self.check(q, k)
        if kind not in ("line", "cubic") or not 0 < horizon <= 1e4 or not 0 <= slack <= 0.1:
            raise ValueError("Undefined interpolation")
        grid = seeds(steps, scale)
        hermite = kind == "cubic"
        times = grid.astype(float) * (horizon / steps)
        probes = self.directions(v, times, hermite)
        base = self.canonical(probes @ self.z.T)
        start, ids, stats = self.kernel.path(
            self.z, self.r, v, grid, base, k, horizon, hermite, slack, self.radius
        )
        stats.update(
            seeds=len(grid),
            anchor_bytes=base.nbytes,
            first_dots=base.size,
            products=base.size + stats["additional_dots"],
            cells=(steps + 1) * self.n,
        )
        return Runs(start, ids, steps + 1), stats

    def full(self, q, k, steps, block=64, horizon=256.0):
        """Straight batched matrix products, exact top-k on each row, and compressed output."""
        self.check(q, k)
        if not (
            type(steps) is int
            and 1 <= steps <= 2**21
            and type(block) is int
            and block > 0
            and horizon > 0
        ):
            raise ValueError("Check grid")
        x = Writer()
        for a in range(0, steps + 1, block):
            t = np.arange(a, min(steps + 1, a + block)) * (horizon / steps)
            ids, _ = self.exact(q, k, t)
            x.add(ids)
        return x.finish()

    def projected(self, q, k, steps, block=64, horizon=256.0, tolerance=1e-10):
        """Direct uniform time grid via greedy projection of the query trajectory.

        Revisit rows whose cutoff might be affected by the residual. Each grid point is still
        ranked separately. Keep the error of the actual constructed basis, even after truncation.
        """
        v = self.check(q, k)
        if (
            type(steps) is not int
            or steps < 1
            or steps > 65536
            or type(block) is not int
            or block <= 0
            or not 0 < horizon <= 1e4
            or not np.isfinite(tolerance)
            or tolerance < 0
        ):
            raise ValueError("Check uniform grid")
        t = np.arange(steps + 1) * (horizon / steps)
        u = self.directions(v, t)
        rem = u.copy()
        basis = []
        factors = []
        for _ in range(min(self.d, 64)):
            sizes = np.einsum("ij,ij->i", rem, rem)
            loc = sizes.argmax()
            if sizes[loc] < max(tolerance, 1e-14) ** 2:
                break
            b = rem[loc] / np.sqrt(sizes[loc])
            basis.append(b)
            coeff = rem @ b
            factors.append(coeff)
            rem -= coeff[:, None] * b
        mat = np.array(basis or [np.zeros(self.d)])
        projected = mat @ self.z.T
        coords = np.column_stack(factors or [np.zeros(len(u))])
        residual = u - coords @ mat
        bound = self.radius * np.linalg.norm(residual, axis=1) + 3e-12
        x = Writer()
        revisit = 0
        for a in range(0, len(t), block):
            val = coords[a : a + block] @ projected
            ids, gap = self.kernel.sets(self.canonical(val), k)
            extra = np.flatnonzero(gap <= 2 * bound[a : a + block])
            if len(extra):
                revisit += len(extra)
                ids[extra] = self.exact(v, k, t[a + extra])[0]
            x.add(ids)
        return x.finish(), dict(rank=len(mat), refined=revisit, largest=float(bound.max()))
