"""Features of the distribution over legal spans conditional on a chosen paragraph."""

import numpy as np

from .beacon import require

TEMPERATURES = (1.0, 2.0)
ITEMS = (
    "mass",
    "entropy",
    "f1",
    "disjoint",
    "start",
    "end",
    "size",
    "left",
    "right",
    "length",
    "inside",
    "contains",
)
DIM = len(TEMPERATURES) * len(ITEMS)


def uncertainty(raw, lengths, packet):
    n = len(lengths)
    require(
        raw.ndim == 3
        and raw.shape[0] == n
        and raw.shape[2] == 3
        and raw.dtype == np.float16
        and packet.shape == (n, 6)
        and np.isfinite(raw).all()
        and (lengths > 0).all()
        and (lengths <= raw.shape[1]).all()
        and (packet[:, 1] <= lengths).all()
        and (packet[:, 0] < packet[:, 1]).all()
        and (packet[:, 0] >= 0).all()
        and (packet[:, 1] - packet[:, 0] <= 30).all()
        and (packet[:, :2] == np.floor(packet[:, :2])).all(),
        "Bad span observations",
    )
    m = raw.shape[1]
    a = np.arange(m)[None, :, None]
    width = np.arange(1, min(30, m) + 1)[None, None, :]
    b = a + width
    x, y = packet[:, 0, None, None].astype(int), packet[:, 1, None, None].astype(int)
    valid = b <= lengths[:, None, None]
    z = (
        raw[:, :, 0].astype("f")[:, :, None]
        + raw[:, :, 1].astype("f")[:, np.minimum(b[0] - 1, m - 1)]
    )
    score = np.where(valid, z, -np.inf)
    winner = score.reshape(n, -1).argmax(1)
    require(
        np.array_equal(winner, ((x * width.size + y - x - 1).ravel())),
        "Span and distribution differ",
    )
    peak = score.max((1, 2), keepdims=True)
    common = np.maximum(0, np.minimum(b, y) - np.maximum(a, x))
    overlap = 2.0 * common / (width + y - x)
    quantities = (
        overlap,
        common == 0,
        a == x,
        b == y,
        width == y - x,
        np.abs(a - x),
        np.abs(b - y),
        width,
        (a >= x) & (b <= y),
        (a <= x) & (b >= y),
    )
    values = []
    for temp in TEMPERATURES:
        centered = (score - peak).astype(float) / temp
        u = np.exp(centered)
        total = u.sum((1, 2))
        u /= total[:, None, None]
        entropy = np.log(total) - (u * np.where(valid, centered, 0.0)).sum((1, 2))
        values.extend([1.0 / total, entropy, *[(u * t).sum((1, 2)) for t in quantities]])
    result = np.column_stack(values).astype("f")
    require(result.shape == (n, DIM) and np.isfinite(result).all(), "Invalid span features")
    return result
