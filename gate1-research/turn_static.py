"""Independent state-space controls, including very short passages with a paid low-rank map."""

import struct
import zlib

import numpy as np
import qa_direct as raw
from turn_neural import beam, reconstruction

MAGIC = b"VTS1"
MODES = ("svd", "rvq", "neural")
STATIC = ("pca", "opq", *MODES)
WIDTHS = (16, 32, 64, 128)
RATES = (12, 13, 16)


def rank_fit(x, p, cap):
    n = len(x)
    best = None
    for d in WIDTHS:
        y = x @ p["basis"][:, :d]
        vec = np.linalg.eigh(y.T @ y)[1][:, ::-1]
        for b in range(1, 9):
            count = min(d, n, (cap - 32) // (d + 4 + (n * b + 7) // 8))
            z = np.zeros_like(y)
            pieces = []
            for j in range(count):
                vstep, vcode = raw.vec_part(vec[:, j])
                v = vcode.astype("f4") * float(vstep)
                offset = (y - z) @ v / (v @ v)
                m = (1 << b) - 1
                step = np.float16(max(2.0 * np.abs(offset).max() / m, 1.0e-6))
                code = np.rint(offset / float(step) + m / 2).astype(int).clip(0, m)
                z += np.outer(float(step) * (code - m / 2), v)
                pieces.append(struct.pack("<ee", vstep, step) + vcode.tobytes() + raw.pack(code, b))
            if count:
                loss = np.square(y - z).sum(dtype="f8") - np.square(y).sum(dtype="f8")
                if best is None or loss < best[0]:
                    best = (loss, b, d, count, b"".join(pieces))
    if best is None:
        raise ValueError("Insufficient bytes even for the minimum rank")
    return best[1:]


def fit(h, static, nets, method, cap):
    if method in ("pca", "opq"):
        return raw.fit(h, static, method, cap)
    n = len(h)
    x = h - static["mu"]
    if method == "svd":
        b, d, r, body = rank_fit(x, static, cap)
    else:
        bits = max(k for k in RATES if (k * n + 7) // 8 + 32 <= cap)
        if method == "rvq":
            bank = dict(first=static["coarse"], second=static[f"second{bits}"])
            a, b = beam(x, bank, neural=False)
        elif method == "neural":
            a, b = beam(x, nets[bits])
        else:
            raise ValueError("Unknown additive quantizer")
        body = a.astype("u1").tobytes() + raw.pack(b, bits - 8)
        b, d, r = bits, 0, 2
    h = raw.HEADER.pack(MAGIC, 1, MODES.index(method), b, d, n, cap, len(body), r, 0, 0, 0)[:-4]
    wire = h + struct.pack("<I", zlib.crc32(body, zlib.crc32(h))) + body
    if len(wire) > cap:
        raise ValueError("Rate overrun")
    return wire.ljust(cap, b"\0"), dict(
        header=32, body=len(body), padding=cap - len(wire), width=b, rank=r, channels=d
    )


def solve(w, p, nets):
    if w[:4] == raw.MAGIC:
        if raw.read(w)[0] not in ("pca", "opq"):
            raise ValueError("Unexpected legacy method")
        return raw.solve(w, p)
    if len(w) < 32:
        raise ValueError("Truncated header")
    tag, v, k, b, d, n, cap, size, r, z, x, crc = raw.HEADER.unpack_from(w)
    data = w[32 : 32 + size]
    if (
        tag != MAGIC
        or v != 1
        or k >= len(MODES)
        or not 1 <= n <= 1024
        or len(w) != cap
        or z
        or x
        or len(data) != size
        or any(w[32 + size :])
        or crc != zlib.crc32(data, zlib.crc32(w[:28]))
    ):
        raise ValueError("Invalid state record")
    method = MODES[k]
    if method == "svd":
        octets = (n * b + 7) // 8
        if (
            d not in WIDTHS
            or not 1 <= b <= 8
            or not 1 <= r <= min(d, n)
            or size != r * (d + 4 + octets)
        ):
            raise ValueError("Invalid low-rank measurement")
        out = np.zeros((n, d), "f4")
        for j in range(r):
            start = j * (d + 4 + octets)
            vstep, step = struct.unpack_from("<ee", data, start)
            if not np.isfinite([vstep, step]).all() or min(vstep, step) <= 0:
                raise ValueError("Invalid scalar quantization")
            v = np.frombuffer(data, "i1", count=d, offset=start + 4).astype("f4") * vstep
            pos = start + 4 + d
            code = raw.unpack(data[pos : pos + octets], n, b)
            out += np.outer(step * (code - ((1 << b) - 1) / 2.0), v)
        return p["mu"] + out @ p["basis"][:, :d].T
    if b not in RATES or d or r != 2 or size != (n * b + 7) // 8:
        raise ValueError("Invalid residual stream")
    i = np.frombuffer(data, "u1", count=n)
    j = raw.unpack(data[n:], n, b - 8)
    if method == "rvq":
        return p["mu"] + p["coarse"][i] + p[f"second{b}"][j]
    return p["mu"] + reconstruction(nets[b], i, j)
