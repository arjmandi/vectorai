"""A short polynomial for direction, certified against a longer unnormalized curve."""

from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np

from .bend import DIM, ORDER, PIECES, RANK, SIZE, weights
from .orient import angles
from .portrait import ensure

DEGREES = (4, 6, 8)
PREFIX = (2, 3, 4, 6, 8)
TRIALS = tuple((k, p) for k in PREFIX for p in DEGREES)
BASIS = 1.00001
DGUARD = 3e-10
PRODUCT_GUARD = 5e-13
EPS = 2.0**-24
GAMMA = 2 * DIM * EPS / (1 - 2 * DIM * EPS)
MATRIX = BASIS * (EPS + (1 + EPS) * GAMMA) + 1e-10


def price(k, p):
    ensure((k, p) in TRIALS)
    return 4 * (DIM * RANK + PIECES * (ORDER * (RANK + 1) + k * p + 1))


def bernstein(x, p):
    x = np.asarray(x, float)
    return np.stack([comb(p - 1, i) * x**i * (1 - x) ** (p - 1 - i) for i in range(p)], axis=-1)


@lru_cache(maxsize=100)
def product_matrix(p, q):
    """Eager compilation once for the small orders used by the writer."""
    z = np.zeros((p * q, p + q - 1))
    for i in range(p):
        for j in range(q):
            z[i * q + j, i + j] = comb(p - 1, i) * comb(q - 1, j) / comb(p + q - 2, i + j)
    z.setflags(write=False)
    return z


def contract(z):
    p, q = z.shape[-2:]
    return z.reshape(-1, p * q) @ product_matrix(p, q)


def dot(a, b):
    return contract(a @ b.swapaxes(-1, -2))


def times(a, b):
    return contract(a[:, :, None] * b[:, None, :])


def upper(x):
    ensure(np.isfinite(x).all() and (x >= 0).all())
    v = np.nextafter(np.asarray(x, "f"), np.float32(np.inf))
    ensure(np.all(np.isfinite(v)) and (v.astype(float) >= x).all())
    return v


def rounded(original):
    out = original.astype("<f4")
    diff = np.linalg.norm(original[..., :RANK] - out[..., :RANK], axis=-1)
    out[..., RANK] = upper(original[..., RANK] + BASIS * diff + DGUARD)
    return out


def polynomial(full, k, p):
    """Interpolate at interior points. The bound will use the actual saved coefficients."""
    x = 0.5 * (1 + np.cos(angles(p)))
    f = weights(x) @ full
    norms = np.linalg.norm(f, axis=-1, keepdims=True)
    values = f[:, :, :k] / np.maximum(norms, 1e-100)
    z = np.linalg.inv(bernstein(x, p)) @ values
    return z.astype("<f4")


def radius(a, err, c):
    """Piecewise upper bound on the error in a unit query score, including initial dots."""
    k = c.shape[2]
    t = dot(a, a)
    u = dot(c, c)
    m = dot(a[:, :, :k], c)
    both = times(t, times(1 + u, 1 + u))
    sq = times(m, m)
    square = times(sq, np.ones((len(a), both.shape[1] - sq.shape[1] + 1)))
    # Uniform guards for double arithmetic, not formal interval arithmetic.
    scale = np.maximum(1e-100, np.max(np.abs(t), axis=1))
    slack = PRODUCT_GUARD * np.maximum(1, np.max(np.abs(u), axis=1)) ** 2
    h = np.maximum(0, (both - 4 * square).max(1)) + scale * slack
    tl = t.min(1) - scale * PRODUCT_GUARD
    ul = np.maximum(0, u.min(1) - slack)
    ml = m.min(1) - np.sqrt(scale) * slack
    d = err.max(1)
    ensure((d >= 0).all())
    good = (tl > d**2) & (ml > 0)
    # A finite radius of four marks an interval on which the screening pass abstains.
    low = np.where(good, tl, 1.0)
    den = low * (1 + ul) + 2 * np.sqrt(low) * np.maximum(ml, 0)
    e = BASIS * np.sqrt(h / den) + 2 * d / np.sqrt(low)
    e += MATRIX * np.sqrt(k * np.maximum(0, u.max(1) + slack)) + DGUARD
    return upper(np.where(good, np.minimum(4.0, e), 4.0))


@dataclass
class Record:
    basis: np.ndarray
    control: np.ndarray
    panel: np.ndarray
    k: int
    p: int

    @property
    def size(self):
        return self.basis.nbytes + self.control.nbytes + self.panel.nbytes

    @property
    def n(self):
        return self.basis.shape[1]

    def verify(self):
        n, k, p = self.n, self.k, self.p
        ensure(2 <= n <= 20000 and (k, p) in TRIALS and self.size == price(k, p) * n <= SIZE * n)
        ensure(
            self.basis.shape == (RANK, n, DIM)
            and self.control.shape == (PIECES, n, ORDER, RANK + 1)
            and self.panel.shape == (PIECES, n, p * k + 1)
        )
        ensure(
            all(
                x.flags.c_contiguous and x.dtype == np.dtype("<f4") and np.isfinite(x).all()
                for x in (self.basis, self.control, self.panel)
            )
        )
        ensure((self.panel[:, :, -1] > 0).all() and (self.control[:, :, :, -1] > 0).all())
        b = self.basis.transpose(1, 0, 2).astype(float)
        ensure(np.max(np.linalg.norm(b @ b.swapaxes(1, 2) - np.eye(RANK), axis=(1, 2))) < 1e-5)
        return self

    def save(self, path):
        self.verify()
        tmp = path.with_suffix(".stage")
        with tmp.open("wb") as file:
            for a in (self.basis, self.control, self.panel):
                a.tofile(file)
        ensure(tmp.stat().st_size == self.size)
        tmp.replace(path)


def load(path, k, p):
    n = path.stat().st_size // price(k, p)
    ensure(n * price(k, p) == path.stat().st_size and 2 <= n <= 20000)
    with path.open("rb") as f:

        def array(shape):
            return np.fromfile(f, "<f4", count=np.prod(shape)).reshape(shape)

        return Record(
            array((RANK, n, DIM)),
            array((PIECES, n, ORDER, RANK + 1)),
            array((PIECES, n, p * k + 1)),
            k,
            p,
        ).verify()


def build(basis, ctrl, k, p):
    ensure((k, p) in TRIALS)
    n = len(basis)
    b = np.ascontiguousarray(basis.transpose(1, 0, 2), dtype="<f4")
    c = np.ascontiguousarray(rounded(ctrl).transpose(1, 0, 2, 3))
    full = c.reshape(-1, ORDER, RANK + 1).astype(float)
    a = full[:, :, :RANK]
    z = polynomial(a, k, p)
    e = radius(a, full[:, :, RANK], z.astype(float))
    panel = np.concatenate([z.reshape(PIECES * n, -1), e[:, None]], axis=-1)
    return Record(b, c, panel.reshape(PIECES, n, -1), k, p).verify()
