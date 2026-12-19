"""Squared Euclidean distance to measured half-spaces, in integer plane coordinates."""

import numpy as np
from turn_planes import GRID, MAX
from turn_wire import values

INF = 63
STEP = 16
BINS = 5


def distance(z, signs, centers):
    if (
        z.ndim != 3
        or signs.ndim != 2
        or centers.shape != signs.shape
        or z.shape[::2] != signs.shape
        or signs.shape[1] > MAX
        or not all(np.issubdtype(x.dtype, np.integer) for x in (z, signs, centers))
        or not np.isin(signs, (-1, 0, 1)).all()
        or np.any(z > 1000000)
        or np.any(z < -1000000)
        or np.any(centers > 1000000)
        or np.any(centers < -1000000)
    ):
        raise ValueError("Invalid plane inputs")
    d = z.astype("i8") - centers[:, None, :].astype("i8")
    deficits = np.minimum(d * signs[:, None, :].astype("i8"), 0)
    return np.sum(deficits * deficits, axis=2, dtype="i8")


def geometry(p, pkt):
    v = values(p, pkt["g"], pkt["level"], pkt["gain"])
    u = v["expected"] * GRID
    if not np.all(np.rint(u) == u):
        raise ValueError("Expected integer public centers")
    z = u.astype("i8")
    s = pkt["signs"]
    c = pkt["center"]
    d = distance(z, s, c)
    nominal = (((z >= c[:, None, :]) == (s > 0)[:, None, :]) | (s == 0)[:, None, :]).all(2)
    bins = np.clip(np.count_nonzero(s, axis=1) - 3, 0, BINS - 1)
    return d, v["valid"], nominal & v["valid"], bins


def radii(d, required, bins):
    if d.shape != required.shape or not required.any(1).all() or required.dtype != np.dtype(bool):
        raise ValueError("A required target is missing")
    if len(bins) != len(d) or np.any(bins < 0) or np.any(bins >= BINS):
        raise ValueError("Wrong bins")
    thresholds = (np.arange(INF, dtype="i8") * STEP) ** 2
    labels = np.where(required, d, np.iinfo("i8").max).min(1)
    code = np.zeros(BINS, dtype="i8")
    np.maximum.at(code, bins, np.searchsorted(thresholds, labels))
    return code


def support(d, valid, bins, code):
    if len(code) != BINS or np.any(code < 0) or np.any(code > INF):
        raise ValueError("Unknown tolerance")
    t = code[bins, None]
    mask = valid & ((t == INF) | (d <= (STEP * t) ** 2))
    if not mask.any(1).all():
        raise ValueError("Empty support")
    return mask
