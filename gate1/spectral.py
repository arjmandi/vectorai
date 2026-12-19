"""Portable low-rank spatial coefficients, a coupled inverse problem and static controls."""

import struct
import zlib

import numpy as np
from record import STEPS, quantize, unpack

MAGIC = b"VSF1"
HEADER = struct.Struct("<4sBBBBIIIIII")
FAMILIES = ("ode", "linear", "direct")
D = 24
M = 9
LAMBDA = 0.5
ALPHA = 0.5
A = -np.expm1(-LAMBDA) / LAMBDA
L = 0.48 + 0.21 * (ALPHA + (1 + ALPHA) * np.exp(ALPHA))
B = np.expm1(L - LAMBDA) / (L - LAMBDA)
BOUND = (B - A) / A


def transform(y):
    """Orthonormal, real harmonic analysis down each offset of a repeated layout."""
    n, d = y.shape
    if n == 0 or n % M:
        raise ValueError("Invalid spatial layout")
    s = n // M
    block = y.reshape(s, M, d)
    f = np.fft.rfft(block, axis=0, norm="ortho")
    out = np.empty_like(block, dtype=float)
    out[0] = f[0].real
    if s % 2 == 0:
        out[-1] = f[-1].real
    z = f[1 : (s + 1) // 2] * np.sqrt(2.0)
    out[1 : 2 * len(z) + 1 : 2] = z.real
    out[2 : 2 * len(z) + 1 : 2] = z.imag
    return out.reshape(n, d)


def synthesize(coef):
    n, d = coef.shape
    if n == 0 or n % M:
        raise ValueError("Invalid spatial layout")
    s = n // M
    block = coef.reshape(s, M, d)
    f = np.zeros((s // 2 + 1, M, d), complex)
    f[0] = block[0]
    if s % 2 == 0:
        f[-1] = block[-1]
    count = (s - 1) // 2
    f[1 : count + 1] = (block[1 : 2 * count + 1 : 2] + 1j * block[2 : 2 * count + 1 : 2]) / np.sqrt(
        2.0
    )
    return np.fft.irfft(f, n=s, axis=0, norm="ortho").reshape(n, d)


def expand(coef, ids, n):
    x = np.zeros((n, coef.shape[1]))
    x[ids] = coef
    return synthesize(x)


def attention(z):
    mean = z.reshape(-1, M, D).mean(axis=0)
    logits = (z @ np.roll(mean, 1, axis=1).T) * (ALPHA / D)
    logits = np.exp(logits)
    logits /= logits.sum(axis=1, keepdims=True)
    return logits @ np.roll(mean, -1, axis=1)


def field(h, disable=False):
    z = np.tanh(h)
    out = 0.12 * (np.roll(h, 1, axis=1) - np.roll(h, -1, axis=1) + z * np.roll(z, 1, axis=1))
    if not disable:
        out += 0.21 * attention(z)
    return out


def endpoint(c, family, reference=False, disable=False):
    if family == "linear":
        return A * c
    if family == "direct":
        return A * c + 0.4 * field(A * c, disable)
    if family != "ode":
        raise ValueError("Unknown reader")
    h = np.zeros_like(c, dtype=float)

    def f(u):
        return c - LAMBDA * u + field(u, disable)

    if reference:
        from scipy.integrate import solve_ivp

        exact = solve_ivp(
            lambda t, y: f(y.reshape(h.shape)).ravel(),
            (0, 1),
            h.ravel(),
            t_eval=[1.0],
            method="DOP853",
            rtol=2e-9,
            atol=1e-10,
        )
        if not exact.success:
            raise ArithmeticError(exact.message)
        return exact.y[:, 0].reshape(h.shape)
    dt = 1 / STEPS
    for _ in range(STEPS):
        a = f(h)
        b = f(h + 0.5 * dt * a)
        d = f(h + 0.5 * dt * b)
        e = f(h + dt * d)
        h += dt / 6 * (a + 2 * b + 2 * d + e)
    return h


def inverse(y, ids, family, steps=9):
    target = transform(y)[ids]
    theta = target / A
    if family != "linear":
        for _ in range(steps):
            z = endpoint(expand(theta, ids, len(y)), family)
            theta += (target - transform(z)[ids]) / A
    return theta


def choices(n, cap, bits):
    if n % M or not 1 <= n <= 65535 or not 2 <= bits <= 8:
        raise ValueError("Invalid spatial extent or precision")
    k = min(n, (cap - HEADER.size) // (4 + 3 * bits))
    if k <= 0:
        raise ValueError("No complete mode fits")
    return k


def encode(theta, ids, n, cap, bits, family, use):
    k = len(ids)
    if (
        k != choices(n, cap, bits)
        or theta.shape != (k, D)
        or not np.isfinite(theta).all()
        or not 0 <= use < 10
        or not np.all((0 <= ids) & (ids < n))
        or len(np.unique(ids)) != k
    ):
        raise ValueError("Invalid selection")
    order = np.argsort(ids)
    payload, rounded = quantize(theta[order], bits)
    body = ids[order].astype("<u2").tobytes() + payload
    size = HEADER.size + len(body)
    header = HEADER.pack(MAGIC, 1, FAMILIES.index(family), bits, use, n, k, size, M, 0, 0)[:-4]
    check = zlib.crc32(body, zlib.crc32(header))
    assert size <= cap
    return (header + struct.pack("<I", check) + body).ljust(cap, b"\0")


def read(data):
    magic, v, f, bits, use, n, k, size, block, reserved, check = HEADER.unpack_from(data)
    if (
        magic != MAGIC
        or v != 1
        or f >= len(FAMILIES)
        or use >= 10
        or block != M
        or reserved
        or k != choices(n, len(data), bits)
        or size != HEADER.size + k * (4 + 3 * bits)
        or any(data[size:])
    ):
        raise ValueError("Invalid spectral layout")
    body = data[HEADER.size : size]
    if check != zlib.crc32(body, zlib.crc32(data[: HEADER.size - 4])):
        raise ValueError("Corrupt coefficients")
    ids = np.frombuffer(body[: 2 * k], dtype="<u2").astype(int)
    scales = np.frombuffer(body[2 * k : 4 * k], dtype="<f2").astype(float)
    limit = (1 << (bits - 1)) - 1
    code = unpack(body[4 * k :], k * D, bits).astype(int).reshape(k, D) - limit
    if (
        ids[-1] >= n
        or (np.diff(ids) <= 0).any()
        or (code > limit).any()
        or not np.all(np.isfinite(scales) & (scales > 0))
    ):
        raise ValueError("Noncanonical spectral record")
    return FAMILIES[f], n, ids, scales[:, None] * code


def solve(data, q=None, *, reference=False, disable=False):
    if q is not None:
        raise ValueError("No external values")
    family, n, ids, theta = read(data)
    return endpoint(expand(theta, ids, n), family, reference, disable)[None]
