"""One charged frame for direct state controls. Full positions, mixed rates and padding."""

import struct
import zlib

import numpy as np
from qa_direct import HEADER, MAX_BITS, choose, unpack
from turn_neural import beam, reconstruction
from turn_static import STATIC, WIDTHS, rank_fit

MAGIC = b"VRS1"
RATES = (10, 11, 12, 13, 16)
SPLIT = {10: (5, 5), 11: (5, 6), 12: (4, 4, 4), 13: (4, 4, 5), 16: (4, 4, 4, 4)}


def join(p, nets, extra):
    nets = dict(nets)
    for b in (10, 11):
        prefix = f"{b}_"
        nets[b] = {k[len(prefix) :]: v for k, v in extra.items() if k.startswith(prefix)}
    return {**p, **extra}, nets


def layout(n, cap):
    if not 1 <= n <= 2048 or not 32 <= cap <= 65535 or (cap - 32) * 8 < 10 * n:
        raise ValueError("Invalid mixed rate budget")
    count = (cap - 32) * 8
    b = max(k for k in RATES if k * n <= count)
    higher = next((k for k in RATES if k > b), None)
    top = (count - b * n) // (higher - b) if higher is not None else 0
    return ([(slice(0, top), higher, top)] if top else []) + [(slice(top, n), b, n - top)]


def books(p, b):
    if b in (12, 16):
        k = len(SPLIT[b])
        return p[f"rot{k}"], [p[f"c{k}_{i}"] for i in range(k)]
    return p[f"rot_at{b}"], [p[f"c_at{b}_{i}"] for i in range(len(SPLIT[b]))]


def residual(p, b):
    return dict(first=p[f"first{b}"] if b < 12 else p["coarse"], second=p[f"second{b}"])


def counts(p, b):
    c = np.bincount(p["axis"][:b], minlength=MAX_BITS)
    return [(int(j), int(c[j])) for j in np.flatnonzero(c)]


def codes(method, b, x, p, nets):
    if method == "pca":
        u = x @ p["basis"][:, :MAX_BITS]
        for j, k in counts(p, b):
            levels = p["levels"][j, k, : (1 << k)]
            yield np.searchsorted((levels[1:] + levels[:-1]) * 0.5, u[:, j]), k
    elif method == "opq":
        rot, centroids = books(p, b)
        parts = np.array_split(x @ rot, len(centroids), axis=1)
        for part, centers, k in zip(parts, centroids, SPLIT[b], strict=True):
            yield choose(part, centers), k
    else:
        neural = method == "neural"
        q = nets[b] if neural else residual(p, b)
        i, j = beam(x, q, neural=neural)
        first = 7 if b == 10 else 8
        yield i, first
        yield j, b - first


def bits(code, k):
    if np.any((code < 0) | (code >= (1 << k))):
        raise ValueError("Out-of-range code")
    return ((code[:, None] >> np.arange(k)) & 1).astype("u1")


def fit(h, p, nets, method, cap):
    n = len(h)
    allocation = layout(n, cap)
    if method not in STATIC or h.shape != (n, 768) or not np.isfinite(h).all():
        raise ValueError("Invalid inputs")
    x = h - p["mu"]
    if method == "svd":
        b, d, r, body = rank_fit(x, p, cap)
        rounding = ((-b * n) % 8) * r
        used = len(body) * 8 - rounding
        mixed = []
    else:
        rows = []
        mixed = []
        for sl, rate, num in allocation:
            arr = np.column_stack([bits(v, k) for v, k in codes(method, rate, x[sl], p, nets)])
            assert arr.shape == (num, rate)
            rows.append(arr.ravel())
            mixed.append([rate, num])
        stream = np.concatenate(rows)
        used = len(stream)
        rounding = (-used) % 8
        body = np.packbits(stream, bitorder="little").tobytes()
        b = d = r = 0
    head = HEADER.pack(MAGIC, 1, STATIC.index(method), b, d, n, cap, len(body), r, 0, 0, 0)[:-4]
    blob = head + struct.pack("<I", zlib.crc32(body, zlib.crc32(head))) + body
    if len(blob) > cap:
        raise ValueError("Overflow")
    return blob.ljust(cap, b"\0"), dict(
        header=32,
        body=len(body),
        padding=cap - len(blob),
        channels=d,
        rank=r,
        width=b,
        segments=mixed,
        quantized_bits=used,
        fill_bits=rounding,
    )


def rank_read(body, n, b, d, r, p):
    width = (n * b + 7) // 8
    if (
        d not in WIDTHS
        or not 1 <= b <= 8
        or not 1 <= r <= min(d, n)
        or len(body) != r * (width + d + 4)
    ):
        raise ValueError("Inconsistent rank frame")
    out = np.zeros((n, d), "f4")
    for j in range(r):
        start = j * (width + d + 4)
        scale, step = struct.unpack_from("<ee", body, start)
        if not np.isfinite([scale, step]).all() or min(scale, step) <= 0.0:
            raise ValueError("Invalid scale")
        v = np.frombuffer(body, "i1", count=d, offset=start + 4).astype("f4") * scale
        begin = start + d + 4
        idx = unpack(body[begin : begin + width], n, b)
        out += np.outer(step * (idx - ((1 << b) - 1) / 2.0), v)
    return p["mu"] + out @ p["basis"][:, :d].T


def decode(method, b, arr, p, nets):
    pos = 0

    def column(k):
        nonlocal pos
        old = pos
        pos += k
        return arr[:, old:pos] @ (1 << np.arange(k))

    if method == "pca":
        v = np.zeros((len(arr), MAX_BITS), "f4")
        for j, k in counts(p, b):
            v[:, j] = p["levels"][j, k, column(k)]
        y = v @ p["basis"][:, :MAX_BITS].T
    elif method == "opq":
        rot, centroids = books(p, b)
        x = np.column_stack([c[column(k)] for c, k in zip(centroids, SPLIT[b], strict=True)])
        y = x @ rot.T
    else:
        first = 7 if b == 10 else 8
        i, j = column(first), column(b - first)
        if method == "neural":
            y = reconstruction(nets[b], i, j)
        else:
            q = residual(p, b)
            y = q["first"][i] + q["second"][j]
    assert pos == b
    return y


def solve(w, p, nets):
    if len(w) < 32:
        raise ValueError("Missing state header")
    tag, v, k, b, d, n, cap, size, r, x, z, crc = HEADER.unpack_from(w)
    data = w[32 : 32 + size]
    if (
        tag != MAGIC
        or v != 1
        or k >= len(STATIC)
        or len(w) != cap
        or x
        or z
        or len(data) != size
        or any(w[32 + size :])
        or crc != zlib.crc32(data, zlib.crc32(w[:28]))
    ):
        raise ValueError("Invalid state record")
    method = STATIC[k]
    allocation = layout(n, cap)
    if method == "svd":
        return rank_read(data, n, b, d, r, p)
    count = sum(rate * amount for _, rate, amount in allocation)
    if b or d or r or size != (count + 7) // 8:
        raise ValueError("Bad mixed rate shape")
    stream = np.unpackbits(np.frombuffer(data, "u1"), bitorder="little")
    if stream[count:].any():
        raise ValueError("Invalid bit padding")
    restored = []
    start = 0
    for _, rate, amount in allocation:
        end = start + rate * amount
        restored.append(decode(method, rate, stream[start:end].reshape(amount, rate), p, nets))
        start = end
    return p["mu"] + np.concatenate(restored)
