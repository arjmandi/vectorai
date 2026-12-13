"""Small integer streams. Choose the shorter of binary packing and Zstd."""

from struct import pack as emit
from struct import unpack_from

import constriction as ans
import numpy as np
import zstandard as zstd

ZSTD = zstd.ZstdCompressor(level=9)


def _compressed(data):
    compressed = ZSTD.compress(data)
    if len(compressed) < len(data):
        return b"Z" + compressed
    return b"B" + data


def _expand(blob, size):
    if blob[:1] == b"Z":
        if zstd.frame_content_size(blob[1:]) != size:
            raise ValueError("invalid frame size")
        try:
            data = zstd.ZstdDecompressor().decompress(
                blob[1:], max_output_size=size, allow_extra_data=False
            )
        except zstd.ZstdError as exc:
            raise ValueError("invalid compression frame") from exc
    elif blob[:1] == b"B":
        data = blob[1:]
    else:
        raise ValueError("invalid compression type")
    if len(data) != size:
        raise ValueError("wrong payload size")
    return data


def entropy_options(values):
    """ANS alternatives include all model parameters in the byte stream."""
    v = values.astype(np.int32)
    peak = int(abs(v).max())
    if not 1 <= peak <= 65535:
        return
    coder = ans.stream.stack.AnsCoder()
    scale = min(65535, max(1, round(float(np.mean(abs(v))) * 256)))
    model = ans.stream.model.QuantizedLaplace(-peak, peak, 0.0, scale / 256)
    coder.encode_reverse(v, model)
    yield emit("<BHH", 40, peak, scale) + coder.get_compressed().astype("<u4").tobytes()
    if peak <= 4095:
        model = ans.stream.model.Uniform(2 * peak + 1)
        coder = ans.stream.stack.AnsCoder()
        coder.encode_reverse(v + peak, model)
        yield emit("<BH", 41, peak) + coder.get_compressed().astype("<u4").tobytes()
    if peak <= 127 and len(v) <= 65535:
        hist = np.bincount(v + peak, minlength=peak * 2 + 1).astype("<u2")
        model = ans.stream.model.Categorical(hist.astype(np.float32), perfect=False)
        coder = ans.stream.stack.AnsCoder()
        coder.encode_reverse(v + peak, model)
        yield (
            emit("<BH", 42, peak) + hist.tobytes() + coder.get_compressed().astype("<u4").tobytes()
        )


def entropy_decode(blob, n):
    if len(blob) < 3:
        raise ValueError("missing entropy model")
    tag, peak = unpack_from("<BH", blob)
    if not peak:
        raise ValueError("zero alphabet")
    if tag == 40:
        if len(blob) < 5 or not (scale := unpack_from("<H", blob, 3)[0]):
            raise ValueError("invalid Laplace scale")
        model = ans.stream.model.QuantizedLaplace(-peak, peak, 0.0, scale / 256)
        offset, shift = 5, 0
    elif tag == 41:
        model = ans.stream.model.Uniform(2 * peak + 1)
        offset, shift = 3, peak
    else:
        hist = np.frombuffer(blob, "<u2", count=2 * peak + 1, offset=3)
        if hist.sum() != n or n == 0:
            raise ValueError("bad histogram")
        model = ans.stream.model.Categorical(hist.astype(np.float32), perfect=False)
        offset, shift = 3 + hist.nbytes, peak
    state = np.frombuffer(blob, "<u4", offset=offset).astype(np.uint32)
    coder = ans.stream.stack.AnsCoder(state)
    out = coder.decode(model, n).astype(np.int64) - shift
    if not coder.is_empty():
        raise ValueError("trailing entropy data")
    return out


def pack(values):
    """Encode signed integers. Count is supplied by the containing record."""
    values = np.asarray(values, dtype=np.int64)
    zz = np.where(values < 0, -2 * values - 1, 2 * values)
    width = int(zz.max(initial=0)).bit_length()
    if width > 31:
        raise ValueError("value too large")
    if width == 0:
        return bytes([0])
    # Zero-extend to byte boundaries for Zstd, or tightly bit-pack.
    size = 1 if width <= 8 else (2 if width <= 16 else 4)
    data = zz.astype(f"<u{size}").tobytes()
    choices = [bytes([32 + size]) + _compressed(data)]
    if width != 8 * size:
        bitpack = np.packbits(
            ((zz[:, None] >> np.arange(width)) & 1).astype(np.uint8), bitorder="little"
        ).tobytes()
        choices.append(bytes([width]) + _compressed(bitpack))
    choices.extend(entropy_options(values))
    return min(choices, key=len)


def unpack(blob, n):
    if not blob or n < 0:
        raise ValueError("invalid code")
    width = blob[0]
    if width == 0 and len(blob) == 1:
        return np.zeros(n, dtype=np.int64)
    if width in (40, 41, 42):
        return entropy_decode(blob, n)
    if width in (33, 34, 36):
        size = width - 32
        raw = _expand(blob[1:], n * size)
        zz = np.frombuffer(raw, dtype=f"<u{size}").astype(np.int64)
    elif 1 <= width <= 31:
        raw = _expand(blob[1:], (n * width + 7) // 8)
        bits = np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little", count=n * width)
        zz = bits.reshape(n, width) @ (1 << np.arange(width, dtype=np.int64))
    else:
        raise ValueError("unknown width")
    return (zz >> 1) ^ -(zz & 1)


def difference(q, mode):
    if mode in (0, 1, 2):
        return np.diff(q, n=mode, prepend=np.zeros(mode, dtype=np.int64)) if mode else q
    if mode in (12, 24, 25):
        out = q.copy()
        out[mode:] -= q[:-mode]
        return out
    raise ValueError("unknown predictor")


def restore(q, mode):
    if mode in (0, 1, 2):
        for _ in range(mode):
            q = np.cumsum(q)
        return q
    if mode in (12, 24, 25):
        block = np.pad(q, (0, (-len(q)) % mode)).reshape(-1, mode)
        return np.cumsum(block, axis=0).ravel()[: len(q)]
    raise ValueError("unknown predictor")


AR_SCALE = 4096
ORDERS = (4, 12, 25)


def encode_ar(q, order):
    """Open-loop fit on integer indices, exact causal inversion."""
    design = np.lib.stride_tricks.sliding_window_view(np.pad(q, (order, 0)), order)[:-1].copy()
    mat = design.astype(np.float64)
    gram = mat.T @ mat
    gram.flat[:: order + 1] += 1e-8 * (1 + np.trace(gram) / order)
    coeff = np.linalg.solve(gram, mat.T @ q)
    coeff = np.clip(np.rint(coeff * AR_SCALE), -32768, 32767).astype("<i2")
    errors = q - (design @ coeff + AR_SCALE // 2) // AR_SCALE
    return bytes([128 + order]) + coeff.tobytes() + pack(errors)


def encode_layer(q, *, ar=True):
    choices = [bytes([mode]) + pack(difference(q, mode)) for mode in (0, 1, 2, 12, 24, 25)]
    if ar and len(q) > 100 and np.any(q):
        choices.extend(encode_ar(q, k) for k in ORDERS)
    return min(choices, key=len)


def decode_layer(blob, n):
    if not blob:
        raise ValueError("empty layer")
    k = blob[0] - 128
    if k not in ORDERS:
        return restore(unpack(blob[1:], n), blob[0])
    weights = np.frombuffer(blob, dtype="<i2", offset=1, count=k).tolist()
    errors = unpack(blob[1 + 2 * k :], n).tolist()
    out = [0] * k
    for i, err in enumerate(errors):
        pred = sum(map(int.__mul__, weights, out[i : i + k]))
        v = err + (pred + AR_SCALE // 2) // AR_SCALE
        if not -65534 <= v <= 65534:
            raise ValueError("bad AR reconstruction")
        out.append(v)
    return np.array(out[k:], dtype=np.int64)
