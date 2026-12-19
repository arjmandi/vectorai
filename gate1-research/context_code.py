"""Deployment code for a shared, train-only contextual dequantizer."""

import struct
import zlib

import numpy as np

HEADER = struct.Struct("<4sBBBB6I")
MAGIC = b"VCT1"
METHODS = ("identity", "point", "one", "tied", "stack", "ode")


def width(n, k):
    return ((int(k) ** n - 1).bit_length() + 7) // 8


def encode(indices, k, task, mode, method, profile, cap):
    val = 0
    for i in indices[::-1]:
        if not 0 <= i < k:
            raise ValueError("bad code")
        val = val * k + int(i)
    body = val.to_bytes(width(len(indices), k), "little")
    header = HEADER.pack(
        MAGIC, 1, task, mode, METHODS.index(method), profile, len(indices), k, len(body), 0, 0
    )[:-4]
    data = header + struct.pack("<I", zlib.crc32(body, zlib.crc32(header))) + body
    if len(data) > cap:
        raise ValueError("over cap")
    return data.ljust(cap, b"\0")


def read(data):
    if len(data) < 32:
        raise ValueError("incomplete")
    magic, v, task, mode, m, profile, n, k, size, pad, check = HEADER.unpack_from(data)
    body = data[32 : 32 + size]
    if (
        magic != MAGIC
        or v != 1
        or task not in (2, 5, 9)
        or mode >= 2
        or m >= len(METHODS)
        or profile >= 2
        or not (1 <= n <= 65535 and 2 <= k <= 256)
        or width(n, k) != size
        or len(body) != size
        or pad
        or any(data[32 + size :])
        or check != zlib.crc32(body, zlib.crc32(data[:28]))
    ):
        raise ValueError("invalid record")
    value = int.from_bytes(body, "little")
    ids = np.empty(n, int)
    for i in range(n):
        value, ids[i] = divmod(value, k)
    if value:
        raise ValueError("out of range")
    return task, mode, METHODS[m], profile, ids, k


def soft(x, axis):
    ex = np.exp(x - x.max(axis=axis, keepdims=True))
    return ex / ex.sum(axis=axis, keepdims=True)


def dynamics(u, z, p, i=0, disable="", point=False):
    a = str(i) + "_"
    if point:
        f = np.column_stack([u, z])
    else:
        left = np.roll(u, 1, axis=0)
        left[0] = 0
        right = np.roll(u, -1, axis=0)
        right[-1] = 0
        q, k = np.split(u @ p[a + "att"], 2, axis=1)
        mem = soft(q, 1) @ (soft(k, 0).T @ u)
        if disable in ("global", "both"):
            mem *= 0
        if disable in ("local", "both"):
            left *= 0
            right *= 0
        f = np.column_stack([u, z, left, right, mem])
    return np.tanh(f @ p[a + "a"] + p[a + "b"]) @ p[a + "c"] + p[a + "d"]


def predict(z, p, method, steps=4, disable=""):
    if method == "identity":
        return z
    if method in ("point", "one"):
        return z + dynamics(z, z, p, point=method == "point", disable=disable)
    u = z.copy()
    if method in ("stack", "tied"):
        for i in range(4):
            u += 0.25 * (dynamics(u, z, p, i if method == "stack" else 0, disable) - 0.4 * (u - z))
        return u
    if method != "ode":
        raise ValueError("Unknown model")

    def rhs(h):
        return dynamics(h, z, p, disable=disable) - 0.4 * (h - z)

    if steps == 0:
        from scipy.integrate import solve_ivp

        ref = solve_ivp(
            lambda t, h: rhs(h.reshape(z.shape)).ravel(),
            (0, 1),
            z.ravel(),
            method="DOP853",
            rtol=2e-9,
            atol=1e-10,
            t_eval=[1],
        )
        if not ref.success:
            raise ArithmeticError("integration failed")
        return ref.y[:, 0].reshape(z.shape)
    dt = 1 / steps
    for _ in range(steps):
        a = rhs(u)
        b = rhs(u + 0.5 * dt * a)
        c = rhs(u + 0.5 * dt * b)
        d = rhs(u + dt * c)
        u += (dt / 6) * (a + 2 * b + 2 * c + d)
    return u


def solve(data, prior, **kwargs):
    task, mode, method, profile, ids, k = read(data)
    if list(prior["tag"]) != [task, mode, METHODS.index(method), k]:
        raise ValueError("Model mismatch")
    z = prior["centers"][ids].astype(float)
    return predict(z, prior, method, **kwargs)
