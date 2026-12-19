"""Exact all-to-all softmax interaction on a position grid. Reader needs no training data."""

import struct
import zlib
from dataclasses import dataclass

import numpy as np
from record import STEPS, grid, qsize, quantize, unpack

HEADER = struct.Struct("<4sBBBBHHHHIIII")
MAGIC = b"VPA1"
KINDS = ("evolving", "scheduled", "frozen", "direct")
MODES = ("full", "fixed", "schedule", "uniform", "identity", "permuted")


@dataclass(frozen=True)
class Shape:
    kind: str
    bits: int
    a: int
    d: int
    p: int
    n: int

    def __post_init__(self):
        if self.kind not in KINDS or self.bits not in (4, 6, 8):
            raise ValueError("Invalid attention model")
        if not (
            1 <= self.a <= 384
            and 1 <= self.d <= 128
            and 2 <= self.p <= 4096
            and self.p % 2 == 0
            and self.p + 2 <= self.n < 2**24
        ):
            raise ValueError("Invalid attention dimensions")

    @property
    def shapes(self):
        q = (self.d, self.p + (self.a if self.kind == "evolving" else 0))
        v = (self.a, self.p + (0 if self.kind == "direct" else self.a))
        return {"q": q, "k": q, "v": v}

    @property
    def used(self):
        return HEADER.size + sum(qsize(i, j, self.bits) for i, j in self.shapes.values())


def widest(kind, bits, a, d, n, cap):
    best = None
    for p in range(2, min(n - 2, 4096) + 1, 2):
        spec = Shape(kind, bits, a, d, p, n)
        if spec.used > cap:
            break
        best = spec
    return best


def encode(spec, weights, cap):
    if (
        spec.used > cap
        or set(spec.shapes) != set(weights)
        or any(weights[k].shape != shape for k, shape in spec.shapes.items())
    ):
        raise ValueError("Bad weight shape or cap")
    body = b"".join(quantize(weights[k], spec.bits)[0] for k in spec.shapes)
    fields = (
        MAGIC,
        1,
        KINDS.index(spec.kind),
        spec.bits,
        0,
        spec.a,
        spec.d,
        spec.p,
        0,
        spec.n,
        len(body),
        0,
    )
    prefix = HEADER.pack(*fields, 0)[:-4]
    check = zlib.crc32(body, zlib.crc32(prefix))
    data = prefix + struct.pack("<I", check) + body
    assert len(data) == spec.used
    return data.ljust(cap, b"\0")


def read(data):
    magic, version, kind, bits, pad, a, d, p, reserved, n, length, zero, crc = HEADER.unpack_from(
        data
    )
    if magic != MAGIC or version != 1 or kind >= len(KINDS) or zero or reserved or pad:
        raise ValueError("Invalid attention record")
    spec = Shape(KINDS[kind], bits, a, d, p, n)
    body = data[HEADER.size : spec.used]
    if (
        spec.used > len(data)
        or length != len(body)
        or any(data[spec.used :])
        or zlib.crc32(body, zlib.crc32(data[: HEADER.size - 4])) != crc
    ):
        raise ValueError("Corrupt attention record")
    limit = (1 << (bits - 1)) - 1
    pos = 0
    par = {}
    for key, (rows, width) in spec.shapes.items():
        end = pos + qsize(rows, width, bits)
        scale = np.frombuffer(body[pos : pos + 2 * rows], dtype="<f2").astype(float)
        code = (
            unpack(body[pos + 2 * rows : end], rows * width, bits).astype(int).reshape(rows, width)
            - limit
        )
        if not np.isfinite(scale).all() or np.any(scale <= 0) or np.any(code > limit):
            raise ValueError("Noncanonical matrix")
        par[key] = code * scale[:, None]
        pos = end
    assert pos == len(body)
    return spec, par


def features(x, n, p):
    """Same Fourier input function off grid. Its frequencies are independent of text."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.all((0 <= x) & (x <= 1)):
        raise ValueError("Positions outside the unit interval")
    rng = np.random.default_rng(85531)
    freq = np.r_[1, rng.choice(np.arange(2, n // 2), size=p // 2 - 1, replace=False)]
    phase = x[:, None] * (2 * np.pi) * freq
    return np.concatenate([np.cos(phase), np.sin(phase)], axis=1)


def probabilities(q, k):
    logit = q @ k.T / np.sqrt(q.shape[1])
    logit -= logit.max(axis=1, keepdims=True)
    np.exp(logit, out=logit)
    logit /= logit.sum(axis=1, keepdims=True)
    return logit


def attended(q, k, v, block=256):
    return np.concatenate([probabilities(q[j : j + block], k) @ v for j in range(0, len(q), block)])


def rhs(state, spec, par, initial, mode="full", population=None):
    """Independent literal RHS. Optional last rows have zero quadrature mass."""
    n = spec.n if population is None else population
    c, x = state[:, : spec.a], state[:, spec.a :]
    if mode == "fixed" or spec.kind == "frozen":
        source = initial
    elif mode == "schedule" or spec.kind == "scheduled":
        source = x
    else:
        source = state
    if source.shape[1] != par["q"].shape[1]:
        source = np.concatenate([np.zeros_like(c), source], axis=1)
    q, k = source @ par["q"].T, source[:n] @ par["k"].T
    v = state[:n] @ par["v"].T
    if mode == "identity":
        if n != len(state):
            raise ValueError("Identity needs positive mass")
        z = v
    elif mode == "uniform":
        z = v.mean(axis=0, keepdims=True)
    else:
        z = attended(q, k, v)
    return np.concatenate([z - c, -x], axis=1)


def solve(wire, q=None, *, reference=False, mode="full", extra=None):
    if q is not None or mode not in MODES:
        raise ValueError("No external embeddings")
    spec, par = read(wire)
    n, a = spec.n, spec.a
    x = grid(n, spec.p)[0]
    if mode == "permuted":
        x = x[np.random.default_rng(46129).permutation(n)]
    if extra is not None:
        x = np.concatenate([x, features(extra, n, spec.p)])
    if spec.kind == "direct":
        pred = attended(x @ par["q"].T, x[:n] @ par["k"].T, x[:n] @ par["v"].T)
        return pred[None]
    state = np.concatenate([np.zeros((len(x), a)), x], axis=1)

    def f(h):
        return rhs(h, spec, par, x, mode)

    if reference:
        from scipy.integrate import solve_ivp

        sol = solve_ivp(
            lambda _t, h: f(h.reshape(state.shape)).ravel(),
            (0, 1),
            state.ravel(),
            method="DOP853",
            atol=1e-10,
            rtol=2e-9,
            t_eval=[1.0],
        )
        if not sol.success:
            raise ArithmeticError(sol.message)
        return sol.y[:, 0].reshape(state.shape)[None, :, :a].copy()
    ds = 1 / STEPS
    for _ in range(STEPS):
        u = f(state)
        v = f(state + ds / 2 * u)
        w = f(state + ds / 2 * v)
        z = f(state + ds * w)
        state += ds / 6 * (u + 2 * v + 2 * w + z)
    return state[None, :, :a]
