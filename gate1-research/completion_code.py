"""Off-basis attention over a public fact by residual model with no private dictionary."""

import struct
import zlib

import numpy as np
from scene_codec import prototypes

import factor_code as fc
import spectral as law

MAGIC = b"VCP1"
METHODS = (
    "ode",
    "frozen_mass",
    "once",
    "iterate",
    "row",
    "free",
    "nearest",
    "identity",
    "relaxed",
    "repeat",
)
TEMPS = (0.008, 0.04, 0.2)
DEPTH = (0.25, 0.5, 1.0, 2.0)
K = 12


def reframe(data, magic, method, use):
    # Same 32-byte header. The new family and parameter grid occupy two existing bytes.
    size = fc.HEADER.unpack_from(data)[-2]
    h = magic + data[4:5] + bytes([method]) + data[6:7] + bytes([use]) + data[8:28]
    b = data[32 : 32 + size]
    return h + struct.pack("<I", zlib.crc32(b, zlib.crc32(h))) + data[32:]


def encode(wire, method, temp, depth):
    if wire[:4] != fc.MAGIC or wire[5] != law.FAMILIES.index("linear"):
        raise ValueError("linear initialization required")
    i = TEMPS.index(temp) * len(DEPTH) + DEPTH.index(depth)
    return reframe(wire, MAGIC, METHODS.index(method), i)


def read(wire):
    if (
        len(wire) < 32
        or wire[:4] != MAGIC
        or wire[5] >= len(METHODS)
        or wire[7] >= len(DEPTH) * len(TEMPS)
    ):
        raise ValueError("invalid predictor")
    if wire != reframe(wire, MAGIC, wire[5], wire[7]):
        raise ValueError("invalid checksum")
    packet = reframe(wire, fc.MAGIC, law.FAMILIES.index("linear"), 0)
    grid, ids, coef, _ = fc.read(packet)
    t, d = divmod(wire[7], len(DEPTH))
    return grid, ids, law.A * grid.expand(ids, coef), METHODS[wire[5]], TEMPS[t], DEPTH[d]


def bank(prior):
    # Only public, training-derived factor means and low-rank residuals are used.
    keys = np.flatnonzero(prior["lookup"] >= 0)
    typ = np.unravel_index(keys, (6, 8, 7, 4, 5))[0] - 1
    ids = prior["lookup"][keys]
    out = [prior["stationary"][ids[typ == j]].astype(float) for j in (0, 1)]
    for j, k in ((0, 5), (2, 4), (4, 3)):
        chosen = ids[typ == j]
        delta = prototypes(prior, chosen, np.full(len(chosen), j))
        out.append((prior["means"][chosen, None] + delta[:, :k]).reshape(-1, 24))
    return np.vstack(out)


def soft(x):
    v = np.exp(x - x.max(axis=1, keepdims=True))
    return v / v.sum(1, keepdims=True)


class Map:
    def __init__(self, g, ids, z, p):
        self.g, self.ids, self.z = g, ids, z
        table = bank(p)
        distance = (table**2).sum(1) - 2 * z @ table.T
        cols = np.argpartition(distance, K - 1, axis=1)[:, :K]
        # Fixed initial routing, then nonlocal mass as a function of evolving states.
        self.idx = cols + len(table) * (np.arange(len(z)) % 9)[:, None]
        self.pool = table[cols]
        self.fixed = (self.pool**2).sum(-1)
        self.nearest = table[distance.argmin(1)]
        self.count = len(table) * 9

    def project(self, x):
        return self.g.expand(self.ids, self.g.analyze(x)[self.ids])

    def logits(self, x, temp):
        return (2 * np.einsum("nd,nkd->nk", x, self.pool) - self.fixed) / temp

    def mass(self, scores):
        p = soft(scores)
        popularity = np.bincount(self.idx.ravel(), weights=p.ravel(), minlength=self.count)
        return 0.5 * np.log(0.5 + popularity[self.idx])

    def field(self, x, temp, prior=None, project=True):
        s = self.logits(x, temp)
        common = self.mass(s) if prior is None else prior
        v = np.einsum("nk,nkd->nd", soft(s + common), self.pool) - x
        if project:
            v -= self.project(v)
        return v

    def trace(self, method, temp, steps=8, depths=DEPTH):
        x = self.z.copy()
        p = self.mass(self.logits(self.z, temp)) if method == "frozen_mass" else None

        def rhs(u):
            return self.field(u, temp, p, method not in ("relaxed", "repeat"))

        if method == "identity":
            yield depths[0], x
        elif method in ("nearest", "once", "row", "free"):
            if method == "nearest":
                delta = self.nearest - x
            elif method == "row":
                delta = self.field(x, temp, 0, False)
            elif method == "free":
                delta = self.field(x, temp, None, False)
            else:
                delta = rhs(x)
            for d in depths:
                yield d, x + d * delta
        elif method in ("iterate", "repeat"):
            # Direct composition of four independently evaluable blocks with tied weights.
            for d in depths:
                x = self.z.copy()
                for _ in range(4):
                    x += d / 4 * rhs(x)
                yield d, x
        elif method in ("ode", "frozen_mass", "relaxed"):
            dt = 1 / steps
            for i in range(1, round(max(depths) * steps) + 1):
                a = rhs(x)
                b = rhs(x + 0.5 * dt * a)
                c = rhs(x + 0.5 * dt * b)
                d = rhs(x + dt * c)
                x += (dt / 6) * (a + 2 * b + 2 * c + d)
                if i * dt in depths:
                    yield i * dt, x.copy()
        else:
            raise ValueError(method)


def solve(wire, prior, steps=16):
    g, ids, z, mode, temp, t = read(wire)
    mapper = Map(g, ids, z, prior)
    return next(mapper.trace(mode, temp, steps=steps, depths=(t,)))[1]
