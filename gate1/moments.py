"""Attention derivative closure and equally sized direct response functions."""

import struct
import zlib

import numpy as np
from record import STEPS, half, packed_bytes, qsize, quantize, unpack

HEADER = struct.Struct("<4sBBBBHHHHIIII")
KINDS = ("closure", "half_curve", "curve")
MAGIC = b"VMC1"
HEADS = 12
D = 32
CAP = 32768


def used(rank, bits):
    return (
        HEADER.size
        + HEADS * (4 * D + 2 * rank)
        + qsize(HEADS * D, D, bits)
        + 2 * qsize(HEADS * rank, D, bits)
    )


def width(bits, cap=CAP):
    return max(r for r in range(1, 256) if used(r, bits) <= cap)


def encode(params, center, kind, bits, cap=CAP):
    r = params["b"].shape[-1]
    chunks = [half(center), half(params["mu"]), half(params["b"])]
    chunks.extend(quantize(params[key], bits)[0] for key in ("w", "d", "c"))
    body = b"".join(chunks)
    fields = (MAGIC, KINDS.index(kind), bits, 0, 0, HEADS, D, r, 0, len(body), 0, 0)
    prefix = HEADER.pack(*fields, 0)[:-4]
    crc = zlib.crc32(body, zlib.crc32(prefix))
    data = prefix + struct.pack("<I", crc) + body
    if len(data) != used(r, bits) or len(data) > cap:
        raise ValueError("Invalid curvature record size")
    return data.ljust(cap, b"\0")


def read(data):
    magic, k, bits, a, b, g, d, r, c, length, e, f, crc = HEADER.unpack_from(data)
    end = HEADER.size + length
    body = data[HEADER.size : end]
    if (
        magic != MAGIC
        or k >= len(KINDS)
        or bits not in (4, 6, 8)
        or (a, b, g, d, c, e, f) != (0, 0, HEADS, D, 0, 0, 0)
        or not 1 <= r < 256
        or end != used(r, bits)
        or len(data) < end
        or any(data[end:])
        or zlib.crc32(body, zlib.crc32(data[: HEADER.size - 4])) != crc
    ):
        raise ValueError("Damaged response record")
    offset = 0

    def floats(*shape):
        nonlocal offset
        n = int(np.prod(shape))
        result = np.frombuffer(body, "<f2", count=n, offset=offset).reshape(shape).astype(float)
        offset += n * 2
        if not np.isfinite(result).all():
            raise ValueError("Non-finite data")
        return result

    def weights(n):
        nonlocal offset
        scale = floats(g, n, 1)
        size = packed_bytes(g * n * d, bits)
        q = unpack(body[offset : offset + size], g * n * d, bits).reshape(g, n, d).astype(float)
        offset += size
        return (q - ((1 << (bits - 1)) - 1)) * scale

    center = floats(g, d)
    params = {
        "mu": floats(g, d),
        "b": floats(g, r),
        "w": weights(d),
        "d": weights(r),
        "c": weights(r),
    }
    assert offset == len(body)
    return KINDS[k], bits, center, params


def shift(x, axis=2):
    return np.roll(x, 1, axis) - np.roll(x, -1, axis)


def integrate(affine, excite, c, b, reference, feedback):
    beta = np.tanh(b)[:, None, :]

    def field(h, z):
        phase = np.tanh(z)
        a = affine + (excite * phase) @ c + 0.12 * shift(h) + 0.01 * shift(h, 0)
        g = excite * (1 + beta * phase) - 0.5 * z + 0.13 * shift(z)
        if feedback:
            g += 0.25 * (h @ c.transpose(0, 2, 1))
        return a, g

    h, z = np.zeros_like(affine), np.zeros_like(excite)
    if reference:
        from scipy.integrate import solve_ivp

        def rhs(_s, state):
            y = state.reshape(*h.shape[:2], -1)
            return np.concatenate(field(y[..., :D], y[..., D:]), axis=2).ravel()

        sol = solve_ivp(
            rhs,
            (0, 1),
            np.zeros(h.size + z.size),
            method="DOP853",
            atol=1e-10,
            rtol=2e-9,
            t_eval=[1.0],
        )
        if not sol.success:
            raise ArithmeticError(sol.message)
        return sol.y[:, 0].reshape(*h.shape[:2], -1)[..., :D]
    ds = 1 / STEPS
    for _ in range(STEPS):
        a, b1 = field(h, z)
        e, b2 = field(h + a * (ds / 2), z + b1 * (ds / 2))
        g, b3 = field(h + e * (ds / 2), z + b2 * (ds / 2))
        k, b4 = field(h + g * ds, z + b3 * ds)
        h += ds / 6 * (a + 2 * (e + g) + k)
        z += ds / 6 * (b1 + 2 * (b2 + b3) + b4)
    return h


def solve(wire, q, *, reference=False, feedback=True):
    kind, _, center, params = read(wire)
    if q.ndim != 3 or q.shape[1:] != (HEADS, D):
        raise ValueError("Invalid query shape")
    x = (q - center).transpose(1, 0, 2)
    affine = x @ params["w"].transpose(0, 2, 1)
    w = x @ params["d"].transpose(0, 2, 1)
    if kind == "closure":
        h = integrate(affine, w, params["c"], params["b"], reference, feedback)
    else:
        slope = 0.5 if kind == "half_curve" else 1.0
        h = affine + (w * np.tanh(slope * w + params["b"][:, None, :])) @ params["c"]
    return params["mu"] + 0.125 * h.transpose(1, 0, 2)
