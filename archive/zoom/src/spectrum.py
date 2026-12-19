"""Whole-book moments and local readings of the spectral equation in §§495–496."""

from dataclasses import dataclass

import numpy as np

from .native import extension

TIMES = (0.0, 16.0, 256.0)
FLOOR = 1.0e-6


def probes(rates, times, orders):
    t = np.asarray(times, "d")
    r = np.asarray(rates, "d")
    k = np.asarray(orders)
    if (
        t.ndim != 1
        or not len(t)
        or k.shape != t.shape
        or k.dtype.kind not in "iu"
        or k.min() < 0
        or k.max() > 1024
        or r.ndim != 1
        or not len(r)
        or min(r) < 0
        or max(r) > 1
        or not np.isfinite(r).all()
        or min(t) < 0
        or not np.isfinite(t).all()
    ):
        raise ValueError("Check probe temperatures and integer orders")
    return np.exp(-t[:, None] * r) * (-r) ** k[:, None]


@dataclass(frozen=True)
class Moments:
    size: int
    mean: np.ndarray
    centered: np.ndarray

    def range(self, w):
        """Sharp one-row interval from moments alone, allowing unrestricted rows."""
        w = np.asarray(w, "d")
        if w.ndim != 1 or w.shape != self.mean.shape or not np.isfinite(w).all():
            raise ValueError("Check direction")
        c = self.mean @ w
        radius = np.sqrt((1.0 - 1.0 / self.size) * max(0.0, w @ self.centered @ w))
        return c - radius, c + radius

    def reveal(self, vector):
        """Remove one row. The caller must pass a row from this population."""
        v = np.asarray(vector, "d")
        h = self.size
        if h <= 1 or v.shape != self.mean.shape or not np.isfinite(v).all():
            raise ValueError("Check row and number of remaining addresses")
        a = v - self.mean
        return Moments(
            h - 1,
            self.mean - a / (h - 1),
            self.centered - h / (h - 1) * np.outer(a, a),
        )


@dataclass(frozen=True)
class Reading:
    book: np.ndarray
    columns: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    rate: np.ndarray

    def read(self, indices, derivative=True, standard=True):
        """Book is paragraph by mode. Outputs have one row per requested feature."""
        ids = np.asarray(indices)
        if (
            ids.ndim != 1
            or ids.dtype.kind not in "iu"
            or not len(ids)
            or ids.min() < 0
            or ids.max() >= len(self.book)
            or (derivative and not standard)
        ):
            raise ValueError("Check local addresses and requested statistics")
        n = len(self.sd)
        keys = self.columns if derivative else self.columns[:n]
        a = extension("spectrum").observe(self.book, np.ascontiguousarray(ids, "i"), keys)
        return self.features(a, derivative, standard)

    def features(self, a, derivative=True, standard=True):
        n = len(self.sd)
        y = a[:n]
        rows = [y]
        if standard:
            z = (y - self.mean[:n, None]) / self.sd[:, None]
            rows.append(z)
            if derivative:
                rows.append(
                    (a[n:] - self.mean[n:, None]) / self.sd[:, None] - z * self.rate[:, None]
                )
        return np.vstack(rows)


@dataclass(frozen=True)
class Spectrum:
    book: np.ndarray
    basis: np.ndarray
    energy: np.ndarray
    means: np.ndarray
    filters: np.ndarray

    @classmethod
    def write(cls, table, times=TIMES, *, compact=True):
        x = np.asarray(table, "d")
        if x.ndim != 2 or not x.size or not np.isfinite(x).all():
            raise ValueError("Check source matrix")
        v, u = np.linalg.eigh(x.T @ x)
        if v[-1] <= 0.0:
            raise ValueError("A nonzero source matrix is required")
        d = np.maximum(0.0, v[::-1])
        u = np.ascontiguousarray(u[:, ::-1])
        y = x @ u
        b = y.mean(0)
        t = tuple(times)
        f = probes(d / d[0], t * 2, [0] * len(t) + [1] * len(t))
        return cls(np.ascontiguousarray(y, "f" if compact else "d"), u, d, b, f)

    @property
    def bytes(self):
        return sum(a.nbytes for a in (self.book, self.basis, self.energy, self.means, self.filters))

    def projection(self, q):
        x = np.asarray(q, "d")
        if x.shape != self.energy.shape or not np.isfinite(x).all():
            raise ValueError("Check query vector")
        return x @ self.basis

    def moments(self, q, times, orders):
        c = probes(self.energy / self.energy[0], times, orders) * self.projection(q)
        n = len(self.book)
        mean = c @ self.means
        centered = (c * self.energy) @ c.T - n * np.outer(mean, mean)
        return c, Moments(n, mean, centered)

    def ask(self, q, derivative=True, standard=True):
        if derivative and not standard:
            raise ValueError("Standardized rates need a scale")
        n = len(self.filters) // 2
        f = self.filters if derivative else self.filters[:n]
        a = f * self.projection(q)
        if not standard:
            return Reading(self.book, a, np.zeros(n), np.ones(n), None)
        m = a @ self.means
        y = a[:n]
        var = (y * y) @ self.energy / len(self.book) - m[:n] ** 2
        sd = np.sqrt(np.maximum(FLOOR**2, var))
        rate = None
        if derivative:
            cov = (a[n:] * y) @ self.energy / len(self.book) - m[n:] * m[:n]
            rate = np.where(var > FLOOR**2, cov / (sd * sd), 0.0)
        return Reading(self.book, a, m, sd, rate)


def direct(table, q, times=TIMES):
    """Independent check with the original coordinates and a genuine full scan."""
    from .book_heat import Heat

    h = Heat.from_rows(table)
    return scan(table, q, h.modes, h.rates, times)


def scan(table, q, u, r, times=TIMES):
    a = np.asarray(table, "d")
    f = np.exp(-np.asarray(times)[:, None] * r)
    c = (np.asarray(q, "d") @ u) * f
    y = (c @ u.T) @ a.T
    dy = ((c * -r) @ u.T) @ a.T
    sd = y.std(1, keepdims=True)
    z = (y - y.mean(1, keepdims=True)) / np.maximum(FLOOR, sd)
    v = dy - dy.mean(1, keepdims=True)
    numerator = np.where(sd > FLOOR, v - z * (z * v).mean(1, keepdims=True), v)
    return np.vstack((y, z, numerator / np.maximum(FLOOR, sd)))
