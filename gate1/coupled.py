"""Follow-up graph controls with the same 32-byte header allowance as VDE1."""

import struct
import zlib

import numpy as np
from record import HEADER, MAGIC, STEPS, Payload, read_flow

TAG = {"global": b"VGH1", "independent": b"VGI1"}


def retag(data, magic):
    prefix = magic + data[4 : HEADER.size - 4]
    length = struct.unpack_from("<I", prefix, len(prefix) - 4)[0]
    body = data[HEADER.size : HEADER.size + length]
    crc = zlib.crc32(body, zlib.crc32(prefix))
    return prefix + struct.pack("<I", crc) + data[HEADER.size :]


def wrap(data, mode):
    if Payload(data).spec.kind != "flow":
        raise ValueError("Expected flow")
    return retag(data, TAG[mode])


def unwrap(wire):
    mode = next((mode for mode, tag in TAG.items() if wire[:4] == tag), None)
    if mode is None:
        raise ValueError("Unsupported graph")
    data = retag(wire, MAGIC)
    if wrap(data, mode) != wire:
        raise ValueError("Damaged graph header or body")
    return mode, data


def hadamard(x):
    """Normalized Sylvester transform on the last dimension."""
    n = x.shape[-1]
    if n & (n - 1):
        raise ValueError("Need a power of two")
    z = x.copy()
    stride = 1
    while stride < n:
        pairs = z.reshape(*x.shape[:-1], -1, 2, stride)
        old = pairs[..., 0, :].copy()
        pairs[..., 0, :] += pairs[..., 1, :]
        pairs[..., 1, :] = old - pairs[..., 1, :]
        stride *= 2
    return z / np.sqrt(n)


def mix_np(h):
    """Multiply by E.T (D H - H D) E / 2 across sites, using parity blocks."""
    n = h.shape[1]
    m = 1 << (n - 1).bit_length()
    if n != m:
        h = np.pad(h, ((0, 0), (0, m - n), (0, 0)))
    z = hadamard(h.transpose(0, 2, 1).reshape(len(h), h.shape[2], m // 2, 2).swapaxes(-2, -1))
    out = np.stack((z[:, :, 1], -z[:, :, 0]), axis=-1).reshape(len(h), h.shape[2], m)
    return out.transpose(0, 2, 1)[:, :n] / np.sqrt(2.0)


def solve(wire, q=None, *, reference=False):
    mode, data = unwrap(wire)
    s = Payload(data).spec
    a, drive = read_flow(data, q)
    a = a.transpose(0, 2, 1)

    def field(h):
        local = 0.17 * (np.roll(h, 1, -1) - np.roll(h, -1, -1))
        z = drive - 0.7 * h + local
        if mode == "global":
            zh = mix_np(h)
            z += 0.18 * zh
            h = h + 0.375 * zh
        if s.groups == 1:
            return z + np.tanh(h) @ a[0]
        return z + (np.tanh(h).transpose(1, 0, 2) @ a).transpose(1, 0, 2)

    h = np.zeros_like(drive)
    if reference:
        from scipy.integrate import solve_ivp

        def rhs(_time, y):
            return field(y.reshape(h.shape)).ravel()

        result = solve_ivp(
            rhs, (0, 1), h.ravel(), method="DOP853", rtol=2e-9, atol=1e-10, t_eval=[1.0]
        )
        if not result.success:
            raise ArithmeticError(result.message)
        return result.y[:, 0].reshape(h.shape)[..., : s.d].copy()
    ds = 1 / STEPS
    for _ in range(STEPS):
        k1 = field(h)
        k2 = field(h + k1 * (ds / 2))
        k3 = field(h + k2 * (ds / 2))
        k4 = field(h + k3 * ds)
        h += ds / 6 * (k1 + 2 * (k2 + k3) + k4)
    return h[..., : s.d]
