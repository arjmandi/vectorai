"""A piecewise direction curve, with explicit angular error for every query."""

from dataclasses import dataclass
from math import comb, factorial

import numpy as np

from .orient import DIM, GRID, Source, angles, checked, interval, nodes, validate
from .portrait import ensure

PIECES = 8
ORDER = 8
RANK = 8
GUARD = 2.0e-10
SIZE = 4 * DIM * RANK + 8 * PIECES * ORDER * (RANK + 1)
DEPTH = 12
STEPS = PIECES << DEPTH
TRIALS = (1, 2, 3, 4, 6, 8, 10, 11)


def weights(x):
    u = np.asarray(x, dtype=float)
    ensure(np.min(u) >= 0 and np.max(u) <= 1)
    return np.stack(
        [comb(ORDER - 1, i) * u**i * (1 - u) ** (ORDER - 1 - i) for i in range(ORDER)], axis=-1
    )


def location(t):
    x = checked(t) * (PIECES / 4.0)
    j = np.minimum(x.astype(int), PIECES - 1)
    return j, weights(x - j)


def local_raw(c, piece, x):
    """The unnormalized solution, reweighted at the midpoint of this piece."""
    a = 2.0 / PIECES
    m = (piece + 0.5) * 2 * a
    v = c.c * np.exp(m * c.logit)
    b = 0.5 * (c.logit.max() + c.logit.min())
    return ((v / v.sum()) * np.exp(np.outer((2 * x - 1) * a, c.logit - b))) @ c.u


# Converting the samples to Bernstein form is the same operation on each segment.
STANDARD = (1 + np.cos(angles(ORDER))) / 2
INV = np.linalg.inv(weights(STANDARD))


def vertices(c: Source):
    samples = np.stack([local_raw(c, j, STANDARD) for j in range(PIECES)])
    eta = (
        2.0 ** (1 - ORDER)
        * (2 * c.r / PIECES) ** ORDER
        * np.exp(2 * c.r / PIECES)
        / factorial(ORDER)
    )
    control = INV @ samples
    ensure(np.max(abs(weights(STANDARD) @ control - samples)) < GUARD)
    return control, eta


@dataclass
class Curve:
    basis: np.ndarray
    controls: np.ndarray

    def verify(self):
        ensure(
            self.basis.shape == (RANK, DIM)
            and self.basis.dtype == np.dtype("<f4")
            and self.controls.shape == (PIECES, ORDER, RANK + 1)
            and self.controls.dtype == np.dtype("<f8")
            and self.basis.nbytes + self.controls.nbytes == SIZE
            and np.isfinite(self.basis).all()
            and np.isfinite(self.controls).all()
            and (self.controls[:, :, -1] >= GUARD).all()
        )
        b = self.basis.astype(float)
        ensure(np.linalg.norm(b @ b.T - np.eye(RANK)) <= 1.0e-5)

    def coordinates(self, t):
        k, w = location(t)
        return np.einsum("mj,mji->mi", w, self.controls[k])

    def depths(self, t, z):
        x = self.coordinates(t)
        a = x[:, :-1]
        radius = x[:, -1]
        dots = validate(z) @ self.basis.T
        ensure(dots.shape == a.shape)
        num = np.cumsum(dots * a, axis=1)
        rest = np.cumsum((a * a)[:, ::-1], axis=1)[:, ::-1]
        norm = np.sqrt(rest[:, 0])
        left = np.sqrt(np.column_stack([rest[:, 1:], np.zeros(len(a))]))
        d = np.maximum(1.0e-250, norm)[:, None]
        width = (left + 2.0 * radius[:, None]) / d + GUARD
        return interval(num / d, np.where(norm[:, None] > radius[:, None], width, 2.0))


def compile_curve(c: Source):
    b = np.linalg.svd(c.full(np.linspace(0, 4, GRID)), full_matrices=False)[2][:RANK].copy()
    reduced = b.astype("<f4")
    diff = np.linalg.norm(reduced.astype(float) - b)
    v, eta = vertices(c)
    coef = v @ b.T
    radius = np.linalg.norm(v - coef @ b, axis=2)
    radius += diff * np.linalg.norm(coef, axis=2) + eta + GUARD
    curve = Curve(reduced, np.concatenate([coef, radius[:, :, None]], axis=2).astype("<f8"))
    curve.verify()
    return curve


def arrays(chapters):
    records = [compile_curve(c) for c in chapters]
    return np.stack([c.basis for c in records]), np.stack([c.controls for c in records])


def save(path, basis, coef):
    ensure(len(basis) == len(coef) >= 2)
    for b, a in zip(basis, coef, strict=True):
        Curve(b, a).verify()
    stage = path.with_suffix(".stage")
    with stage.open("wb") as file:
        basis.tofile(file)
        coef.tofile(file)
    ensure(stage.stat().st_size == SIZE * len(coef))
    stage.replace(path)


def load(path):
    size = path.stat().st_size
    n = size // SIZE
    ensure(size == n * SIZE and 2 <= n <= 20000)
    with path.open("rb") as file:
        basis = np.fromfile(file, count=n * DIM * RANK, dtype="<f4").reshape(n, RANK, DIM)
        coef = np.fromfile(file, dtype="<f8").reshape(n, PIECES, ORDER, RANK + 1)
    for b, a in zip(basis, coef, strict=True):
        Curve(b, a).verify()
    return basis, coef


def coefficients(chapters, k):
    """Direct interpolation of the unit curve, equivalent to interpolating its scalar score."""
    ensure(k in TRIALS)
    if k == 1:
        return np.stack([c.full([1.0]) for c in chapters]).astype("<f4")
    v = nodes(k)
    a = 2.0 * np.cos(np.arange(k)[:, None] * angles(k)) / k
    a[0] *= 0.5
    return (a @ np.stack([c.full(v) for c in chapters])).astype("<f4")


def halves(x):
    """Independent slow implementation for checking control polygons."""
    pieces = [np.asarray(x)]
    for _ in range(1, len(x)):
        v = pieces[-1]
        pieces.append(0.5 * (v[1:] + v[:-1]))
    return np.stack([v[0] for v in pieces]), np.stack([v[-1] for v in pieces[::-1]])


def enclose(vertices, dots, k=RANK):
    p, e = vertices[:, :-1], vertices[:, -1]
    w = p.sum(axis=0)
    n = np.linalg.norm(w)
    ensure(0 < k <= RANK and np.isfinite(p).all() and (e >= 0).all())
    if not n:
        return -1.0, 1.0
    low = p @ (w / n) - e
    if low.min() <= 0:
        return -1.0, 1.0
    high = np.linalg.norm(p, axis=1) + e
    num = p[:, :k] @ dots[:k]
    error = e + np.linalg.norm(p[:, k:], axis=1)
    lo = np.minimum((num - error) / low, (num - error) / high)
    hi = np.maximum((num + error) / low, (num + error) / high)
    return max(-1.0, lo.min() - GUARD), min(1.0, hi.max() + GUARD)
