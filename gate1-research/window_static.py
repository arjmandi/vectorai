"""Direct baselines on the full cross-sentence target. No extra task identifiers."""

import struct
import zlib

import numpy as np
from window_wire import assemble

from record import pack, packed_bytes, unpack

MAGIC = b"VWS1"
MODES = ("zero", "svd", "scalar", "vq")
HDR = struct.Struct("<4sBBBB6I")
MAX_B = 6


def read(wire):
    if len(wire) < 32:
        raise ValueError("Incomplete header")
    magic, version, m, b, k, n, length, p, q, r, check = HDR.unpack_from(wire)
    if magic != MAGIC or version != 1 or m >= len(MODES) or not 1 <= n <= 65535 or p or q or r:
        raise ValueError("Invalid metadata")
    mode = MODES[m]
    expected = 0 if mode == "zero" else packed_bytes(n, b)
    if mode == "svd":
        expected += 130 + 4
    raw = wire[32 : 32 + length]
    if (
        k
        or expected != length
        or length != len(raw)
        or any(wire[32 + length :])
        or (b != 0 if mode == "zero" else not 1 <= b <= MAX_B)
        or check != zlib.crc32(raw, zlib.crc32(wire[:28]))
    ):
        raise ValueError("Invalid direct packet")
    return mode, n, b, raw


def encode(y, frame, prior, method, cap):
    n = len(y)
    bits = min(MAX_B, (cap - 32 - 134 * (method == "svd")) * 8 // n)
    if method == "zero" or bits < 1:
        method = "zero"
        data = b""
        bits = 0
    elif method == "vq":
        z = prior["c" + str(bits)]
        score = (z * z).sum(1) - 2 * y @ z.T
        data = pack(score.argmin(1), bits)
    elif method == "scalar":
        vals = (y - frame["center"]) @ prior["pca"][:, :bits]
        data = pack((vals > 0).astype(int) @ (1 << np.arange(bits)), bits)
    elif method == "svd":
        vals = (y - frame["center"]) @ frame["basis"]
        vec = np.linalg.eigh(vals.T @ vals)[1][:, -1]
        scale = np.float16(abs(vec).max() / 127)
        codes = np.rint(vec / float(scale)).clip(-127, 127).astype("i1")
        u = codes.astype("f4") * float(scale)
        c = vals @ u / (u @ u)
        lo = np.float16(c.min())
        step = np.float16(max((float(c.max()) - float(lo)) / ((1 << bits) - 1), 2**-16))
        ix = np.rint((c - float(lo)) / float(step)).clip(0, (1 << bits) - 1).astype(int)
        data = struct.pack("<3e", scale, lo, step) + codes.tobytes() + pack(ix, bits)
    else:
        raise ValueError(method)
    h = HDR.pack(MAGIC, 1, MODES.index(method), bits, 0, n, len(data), 0, 0, 0, 0)[:-4]
    blob = assemble(h, data, cap)
    return blob, dict(
        header=32, body=len(data), padding=cap - 32 - len(data), bits=bits, profile=method
    )


def solve(wire, frame, prior):
    m, n, b, blob = read(wire)
    if m == "zero":
        return np.broadcast_to(frame["center"], (n, len(frame["center"]))).copy()
    if m == "svd":
        scale, lo, step = struct.unpack_from("<3e", blob)
        if not (scale > 0 and step > 0 and np.isfinite([scale, lo, step]).all()):
            raise ValueError("Invalid scale")
        v = np.frombuffer(blob, offset=6, count=128, dtype="i1").astype("f4") * scale
        a = lo + step * unpack(blob[134:], n, b).astype("f4")
        return frame["center"] + a[:, None] * (frame["basis"] @ v)
    idx = unpack(blob, n, b)
    if m == "vq":
        return prior["c" + str(b)][idx]
    levels = (idx[:, None] >> np.arange(b)) & 1
    return frame["center"] + prior["means"][np.arange(b), levels] @ prior["pca"][:, :b].T
