"""Shared transforms and paid low-rank fits for complete 384-channel passages."""

import struct
import zlib

import numpy as np

MAGIC = b"VAD1"
HEADER = struct.Struct("<4sBBBBHHIIIII")
MODES = ("pca", "svd", "opq", "rvq")
BLOCKS = (2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24)
D = 384
SUBSPACE = 128
MAX_BITS = 96
BOOKS = 12


def pack(a, b):
    if np.any((a < 0) | (a >= (1 << b))):
        raise ValueError("Invalid value")
    bits = (a.ravel()[:, None] >> np.arange(b)) & 1
    return np.packbits(bits.astype("u1"), bitorder="little").tobytes()


def unpack(blob, n, b):
    raw = np.unpackbits(np.frombuffer(blob, "u1"), bitorder="little")
    if len(blob) != (n * b + 7) // 8 or raw[n * b :].any():
        raise ValueError("Invalid padding")
    return raw[: n * b].reshape(n, b) @ (1 << np.arange(b))


def choose(x, c):
    return ((c * c).sum(1) - 2 * x @ c.T).argmin(1)


def wire(m, n, cap, b, k, data):
    if len(data) + 32 > cap:
        raise ValueError("Static overflow")
    h = HEADER.pack(MAGIC, 1, MODES.index(m), b, k, n, cap, len(data), 0, 0, 0, 0)[:-4]
    blob = h + struct.pack("<I", zlib.crc32(data, zlib.crc32(h))) + data
    return blob.ljust(cap, b"\0"), dict(
        header=32, body=len(data), padding=cap - len(blob), width=b, rank=k
    )


def read(wire):
    if len(wire) < 32:
        raise ValueError("Short static packet")
    tag, v, k, b, r, n, cap, size, w, x, y, crc = HEADER.unpack_from(wire)
    blob = wire[32 : 32 + size]
    if (
        tag != MAGIC
        or v != 1
        or k >= len(MODES)
        or not 1 <= n <= 1024
        or len(wire) != cap
        or w
        or x
        or y
        or len(blob) != size
        or any(wire[32 + size :])
        or crc != zlib.crc32(blob, zlib.crc32(wire[:28]))
    ):
        raise ValueError("Static packet header")
    m = MODES[k]
    if m == "pca":
        ok = 1 <= b <= MAX_BITS and r == 0 and size == (n * b + 7) // 8
    elif m == "svd":
        ok = 1 <= r <= SUBSPACE and 1 <= b <= 8 and size == r * (SUBSPACE + 4 + (n * b + 7) // 8)
    elif m == "opq":
        ok = b == 4 and r in BLOCKS and size == (n * r * b + 7) // 8
    else:
        ok = b == 8 and 1 <= r <= BOOKS and size == n * r
    if not ok:
        raise ValueError("Inconsistent layout")
    return m, n, b, r, blob


def vec_part(u):
    scale = np.float16(max(np.abs(u).max() / 127, 1.0e-6))
    codes = np.rint(u / float(scale)).clip(-127, 127).astype("i1")
    return scale, codes


def rank_fit(y, P, cap):
    # Each component pays a projection vector and two float16 scales.
    n = len(y)
    basis = P["basis"][:, :SUBSPACE]
    x = y @ basis
    vec = np.linalg.eigh(x.T @ x)[1][:, ::-1]
    best = None
    for b in range(1, 9):
        r = min(SUBSPACE, (cap - 32) // (SUBSPACE + 4 + (n * b + 7) // 8))
        if not r:
            continue
        approx = np.zeros_like(x)
        pieces = []
        for j in range(r):
            sv, cv = vec_part(vec[:, j])
            u = float(sv) * cv.astype("f4")
            s = (x - approx) @ u / (u @ u)
            step = np.float16(max(1.0e-6, np.abs(s).max() / ((1 << b) - 1)))
            ids = np.rint((s / float(step) + (1 << b) - 1) / 2).astype(int).clip(0, (1 << b) - 1)
            approx += np.outer(float(step) * (2 * ids - (1 << b) + 1), u)
            pieces.append(struct.pack("<ee", sv, step) + cv.tobytes() + pack(ids, b))
        loss = float(np.sum((x - approx) ** 2))
        if best is None or loss < best[0]:
            best = (loss, b, r, b"".join(pieces))
    if best is None:
        raise ValueError("Cannot fit one rank")
    return best[1:]


def fit(h, p, method, cap):
    n = len(h)
    x = h - p["mu"]
    bits = min(MAX_BITS, 8 * (cap - 32) // n)
    if method == "pca":
        cols = p["axis"][:bits]
        counts = np.bincount(cols, minlength=MAX_BITS)
        z = x @ p["basis"][:, :MAX_BITS]
        code = []
        for j in np.flatnonzero(counts):
            b = int(counts[j])
            v = p["levels"][j, b, : (1 << b)]
            idx = np.searchsorted((v[1:] + v[:-1]) * 0.5, z[:, j])
            code.append((idx[:, None] >> np.arange(b)) & 1)
        data = np.packbits(np.column_stack(code).astype("u1"), bitorder="little").tobytes()
        return wire(method, n, cap, bits, 0, data)
    if method == "svd":
        return wire(method, n, cap, *rank_fit(x, p, cap))
    if method == "opq":
        r = max(k for k in BLOCKS if k * 4 <= bits)
        rot = p[f"rot{r}"]
        x = x @ rot
        chunks = np.array_split(x, r, axis=1)
        vals = [choose(part, p[f"c{r}_{j}"]) for j, part in enumerate(chunks)]
        return wire(method, n, cap, 4, r, pack(np.column_stack(vals), 4))
    if method == "rvq":
        b = min(BOOKS, bits // 8)
        out = []
        for j in range(b):
            c = p["books"][j]
            ix = choose(x, c)
            x = x - c[ix]
            out.append(ix)
        return wire(method, n, cap, 8, b, np.column_stack(out).astype("u1").tobytes())
    raise ValueError("Unknown static method")


def solve(wire, p):
    m, n, b, r, body = read(wire)
    if m == "pca":
        q = unpack(body, n * b, 1).reshape(n, b)
        cnt = np.bincount(p["axis"][:b], minlength=MAX_BITS)
        z = np.zeros((n, MAX_BITS), np.float32)
        a = 0
        for j in np.flatnonzero(cnt):
            w = int(cnt[j])
            index = q[:, a : a + w] @ (1 << np.arange(w))
            z[:, j] = p["levels"][j, w, index]
            a += w
        return p["mu"] + z @ p["basis"][:, :MAX_BITS].T
    if m == "opq":
        vals = unpack(body, n * r, b).reshape(n, r)
        z = np.column_stack([p[f"c{r}_{j}"][vals[:, j]] for j in range(r)])
        return p["mu"] + z @ p[f"rot{r}"].T
    if m == "rvq":
        vals = np.frombuffer(body, "u1").reshape(n, r)
        return p["mu"] + sum(p["books"][j, vals[:, j]] for j in range(r))
    z = np.zeros((n, SUBSPACE), np.float32)
    width = (n * b + 7) // 8
    for j in range(r):
        start = j * (width + 4 + SUBSPACE)
        sv, step = struct.unpack_from("<ee", body, start)
        if not np.isfinite([step, sv]).all() or min(step, sv) <= 0:
            raise ValueError("Invalid scale")
        v = np.frombuffer(body, "i1", count=SUBSPACE, offset=start + 4).astype("f4") * sv
        a = start + 4 + SUBSPACE
        code = unpack(body[a : a + width], n, b)
        z += np.outer(step * (2 * code - (1 << b) + 1), v)
    return p["mu"] + z @ p["basis"][:, :SUBSPACE].T
