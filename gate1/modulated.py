"""Binary feedback coefficients for a shared nonlinear equation family."""

import struct
import zlib

import numpy as np
from record import STEPS, pack, packed_bytes, unpack

HEADER = struct.Struct("<4sBBHIIIIII")
MAGIC = b"VMF1"
WIDTH = 96
MODES = 19
KINDS = ("dynamic", "static")
LOSSES = ("state", "roles")


def layout(n, count):
    sites = (n + 3) // 4
    if n < 12 or count < sites or count > sites * MODES:
        raise ValueError("Invalid binary rate")
    lengths = np.diff((np.arange(sites + 1) * count) // sites)
    return np.arange(MODES)[None, :] < lengths[:, None]


def encode(c, n, kind, loss, cap):
    count = min((cap - HEADER.size) * 8, ((n + 3) // 4) * MODES)
    active = layout(n, count)
    if not np.all(np.abs(c[active]) == 1) or np.any(c[~active] != 0):
        raise ValueError("Expected signs at all and only active coefficients")
    body = pack((c[active] > 0).astype(np.uint8), 1)
    fields = (MAGIC, KINDS.index(kind), LOSSES.index(loss), WIDTH, n, count, MODES, 0, len(body))
    prefix = HEADER.pack(*fields, 0)[:-4]
    checksum = zlib.crc32(body, zlib.crc32(prefix))
    data = prefix + struct.pack("<I", checksum) + body
    if len(data) > cap:
        raise ValueError("Budget exceeded")
    return data.ljust(cap, b"\0")


def read(wire):
    magic, k, loss_id, d, n, count, m, pad, size, crc = HEADER.unpack_from(wire)
    end = HEADER.size + size
    body = wire[HEADER.size : end]
    if (
        magic != MAGIC
        or k >= len(KINDS)
        or loss_id >= len(LOSSES)
        or d != WIDTH
        or m != MODES
        or pad
        or any(wire[end:])
        or len(body) != size
        or size != packed_bytes(count, 1)
        or zlib.crc32(body, zlib.crc32(wire[: HEADER.size - 4])) != crc
    ):
        raise ValueError("Invalid feedback record")
    mask = layout(n, count)
    out = np.zeros(mask.shape)
    out[mask] = unpack(body, count, 1).astype(float) * 2 - 1
    return n, KINDS[k], LOSSES[loss_id], out


def angular(h, axis):
    return np.roll(h, 1, axis) - np.roll(h, -1, axis)


def mix(c):
    return c + 0.125 * angular(c, 0)


def derivative(h, rho, params):
    left, right = np.roll(h, 1, 0), np.roll(h, -1, 0)
    z = np.tanh(h + 0.125 * left - 0.0625 * right)
    drift = params["b"] - 0.7 * h + 0.17 * angular(h, 1) + 0.09 * (left - right)
    return drift + z @ params["m"].T + ((z @ params["v"].T) * rho) @ params["u"].T


def integrate(rho, params, reference):
    h = np.zeros((len(rho), WIDTH))

    def f(state):
        return derivative(state, rho, params)

    if reference:
        from scipy.integrate import solve_ivp

        def rhs(_time, flat):
            return f(flat.reshape(h.shape)).ravel()

        sol = solve_ivp(
            rhs, (0, 1), h.ravel(), method="DOP853", t_eval=[1.0], atol=1e-10, rtol=2e-9
        )
        if not sol.success:
            raise ArithmeticError(sol.message)
        return sol.y[:, 0].reshape(h.shape).copy()
    ds = 1 / STEPS
    for _ in range(STEPS):
        k1 = f(h)
        k2 = f(h + k1 * (ds / 2))
        k3 = f(h + k2 * (ds / 2))
        k4 = f(h + k3 * ds)
        h += ds / 6 * (k1 + 2 * (k2 + k3) + k4)
    return h


def endpoints(c, kind, params, reference=False):
    rho = mix(c)
    if kind == "static":
        return np.tanh(rho @ params["w1"].T + params["b1"]) @ params["w2"].T + params["b2"]
    return integrate(rho, params, reference)


def solve(wire, q=None, *, reference=False, intervention=None, **weights):
    if q is not None:
        raise ValueError("No external inputs")
    n, kind, loss, c = read(wire)
    if intervention == "remove":
        c = np.zeros_like(c)
    elif intervention == "shuffle":
        c = c[np.random.default_rng(8731).permutation(len(c))]
    elif intervention is not None:
        raise ValueError("Unknown intervention")
    expected = (
        {"m": (WIDTH, WIDTH), "u": (WIDTH, MODES), "v": (MODES, WIDTH), "b": (WIDTH,)}
        if kind == "dynamic"
        else {"w1": (110, MODES), "w2": (WIDTH, 110), "b1": (110,), "b2": (WIDTH,)}
    )
    if set(weights) != set(expected) or any(
        weights[k].shape != shape for k, shape in expected.items()
    ):
        raise ValueError("Wrong shared model")
    params = {k: np.asarray(w, dtype=np.float64) for k, w in weights.items()}
    return endpoints(c, kind, params, reference).reshape(-1, 24)[None, :n]
