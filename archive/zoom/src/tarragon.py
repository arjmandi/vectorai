"""A common measure on distinct physical answers from several resolutions of evidence."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .guten import check
from .native import extension
from .sorrel_order import TARGET, estimates

EPS = 1.0e-7


def intensity(p):
    return -np.log1p(-np.clip(p, EPS, 1 - EPS))


def divergence(x, y):
    # 0*log(0/q) is defined by a limit.
    check((x >= 0).all() and (y > 0).all())
    return float((x * np.log(np.where(x > 0, x, 1.0) / y) - x + y).sum())


@dataclass
class Law:
    mass: np.ndarray
    dual: np.ndarray
    one: np.ndarray
    sweeps: int
    gap: float
    residual: float
    drift: float
    constant: float

    @classmethod
    def solve(cls, A, prior, d, w, tolerance=1.0e-7, max_steps=1024):
        check(A.shape == (len(d), len(prior)) and len(w) == len(d))
        v, r, first, it, gap, res, drift, c = extension("tarragon").solve(
            A, prior, d, w, tolerance, max_steps
        )
        out = cls(np.asarray(v), np.asarray(r), np.asarray(first), it, gap, res, drift, c)
        check(
            np.isfinite([gap, res, drift, c]).all()
            and 0 <= res <= tolerance + 1.0e-11
            and drift <= 1.0e-10
        )
        check((out.mass > 0).all() and (out.one > 0).all())
        return out

    def audit(self, A, prior, d, w):
        k = A.any(1)
        limit = prior * np.exp(-(A.T @ self.dual))
        z = A @ self.mass
        y = d * np.exp(self.dual / w)
        check(np.allclose(limit, self.mass, atol=1.0e-15, rtol=1.0e-11))
        check((self.dual[~k] == 0).all())
        primal = divergence(self.mass, prior) + divergence(z * w, d * w)
        dual = float((prior - self.mass).sum() + (w[k] * (d[k] - y[k])).sum() + self.constant)
        check(abs(primal - dual - self.gap) < 1.0e-9 * (1 + abs(primal)))
        return primal, dual


def flatten(e):
    index = {}
    owners = [set() for _ in e.src]
    for i, unit in zip(e.father, e.unit, strict=True):
        owners[i].add(index.setdefault(unit, len(index)))
    return tuple(index), [sorted(x) for x in owners], np.array([index[u] for u in e.unit], "i")


def combine(v, ix, n):
    if n == 0:
        return np.empty(0)
    return np.bincount(ix, weights=v, minlength=n) / np.bincount(ix, minlength=n)


@dataclass
class Space:
    units: tuple
    where: np.ndarray
    prior: np.ndarray
    A: np.ndarray
    addr: np.ndarray
    raw: np.ndarray
    repaired: np.ndarray
    weight: np.ndarray
    nc: int

    @classmethod
    def make(cls, e, page):
        check((e.shard, e.j) == (page.shard, page.j))
        check(np.array_equal(e.src[:, 0], page.chosen))
        data = page.info
        check(np.array_equal(e.src[:, 3:5], data["data"][:, :2]))
        units, lists, ix = flatten(e)
        nu = len(units)
        rows = estimates(e)
        nc = len(e.src)

        def obs(k):
            c, x, y = (u[k] for u in rows)
            return np.r_[c, combine(x, ix, nu), combine(y, ix, nu)]

        raw, repair = obs(0), obs(TARGET)
        crops = list(map(tuple, e.src[:, 3:5]))
        counts = Counter(crops)
        weight = np.r_[[1.0 / counts[k] for k in crops], np.ones(2 * nu)]
        where, prior, A, indices = extension("tarragon").make(
            crops,
            units,
            lists,
            page.ids,
            data["ptr"],
            data["sizes"],
            data["score"],
            intensity(raw[:nc]),
        )
        addr = np.asarray(indices, "i")
        check(where.shape == prior.shape and len(addr) == nu and (prior > 0).all())
        check(A.shape[0] == len(raw) == len(weight) and len(where) >= A.shape[1])
        check((A[:nc].any(0)).all())
        check((A[nc : nc + nu, where[addr, 2]] == np.eye(nu)).all())
        return cls(units, where, prior, A, addr, raw, repair, weight, nc)

    def group(self, values):
        check(len(values) == len(self.prior))
        return np.bincount(self.where[:, 2], weights=values, minlength=self.A.shape[1]).astype("d")

    def fit(self, beta=1.0, weights=(1.0, 1.0, 1.0), repair=False, tolerance=1.0e-7, audit=False):
        col = {1.0: 2, 0.5: 3}[beta]
        pi = self.prior[:, col]
        base = self.group(pi)
        w = self.weight * np.repeat(weights, (self.nc, len(self.units), len(self.units)))
        d = intensity(self.repaired if repair else self.raw)
        law = Law.solve(self.A, base, d, w, tolerance)
        if audit:
            law.audit(self.A, base, d, w)
        return law, pi, base

    def expand(self, mass, ref, base):
        return ref * (mass / base)[self.where[:, 2]]

    def projections(self, vector):
        return self.A @ self.group(vector)

    def simple(self, beta):
        """Non-equilibrium mixtures using the same measurements and physical addresses."""
        col = {1.0: 2, 0.5: 3}[beta]
        flat = self.prior[:, col - 2]
        weighted = self.prior[:, col]
        yield "free", flat
        yield "crop", weighted
        for tag, p in (("plain", self.raw), ("order", self.repaired)):
            x, y = np.split(p[self.nc :], 2)
            predicted = np.zeros(len(flat))
            for key, score in (("exact", x), ("contains", y)):
                predicted[self.addr] = score
                yield tag + "_" + key, predicted.copy()
            a = self.A
            z = a @ self.group(weighted)
            ratio = intensity(p) / np.maximum(z, 1.0e-15)
            count = np.maximum(1, a.T @ self.weight)
            arithmetic = (a.T @ (ratio * self.weight)) / count
            geometric = np.exp((a.T @ (np.log(ratio) * self.weight)) / count)
            yield tag + "_arithmetic", weighted * arithmetic[self.where[:, 2]]
            yield tag + "_geometric", weighted * geometric[self.where[:, 2]]
