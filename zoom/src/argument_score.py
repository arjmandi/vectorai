"""Independent float MaxSim and a lossless change of coordinates on the sphere."""

import numpy as np

from .argument_data import D, N, K
from .native import extension
from .vertex_support import checked_ptr

ANCHOR = 3 / 8
EXTRA = 16
METHODS = ("direct", "raw_packed", "raw_adaptive", "six_packed", "six_adaptive")


def units(x):
    if x.ndim not in (2, 3) or x.shape[-1] != D or not x.size or x.dtype != np.float32:
        raise ValueError("Check input shape and precision")
    scale = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any((scale < 1e-8) | ~np.isfinite(scale)):
        raise ValueError("Invalid input direction")
    return x / scale


def augment(x):
    if x.ndim not in (2, 3) or x.shape[-1] != D or not x.size or x.dtype != np.float32:
        raise ValueError("Invalid dimensionality")
    result = np.empty((*x.shape[:-1], D + EXTRA), "f")
    for j in range(0, len(x), 8192):
        result[j : j + 8192, ..., :D] = units(x[j : j + 8192])
    result[..., D : D + 6] = ANCHOR
    result[..., D + 6 :] = 0.0
    return result


def normalized(x):
    result = np.empty(x.shape, "f")
    for j in range(0, len(x), 8192):
        result[j : j + 8192] = units(x[j : j + 8192])
    return result


def geometry(x):
    rows = x.reshape(-1, D)
    hist = np.zeros(D + 1, np.int64)
    maximum = 0.0
    mean = np.zeros(D)
    for j in range(0, len(rows), 8192):
        a = units(rows[j : j + 8192])
        mean += a.sum(axis=0, dtype=np.float64)
        top = np.abs(a)
        maximum = max(maximum, top.max())
        hist += np.bincount((top > ANCHOR).sum(-1), minlength=D + 1)
    if hist.sum() != len(rows):
        raise ArithmeticError("Incomplete histogram")
    return dict(
        n=len(rows),
        above=int(hist[1:].sum()),
        changed=int(hist[6:].sum()),
        maximum=float(maximum),
        center=float(np.linalg.norm(mean) / len(rows)),
    )


def check(ids, scores, n):
    if (
        ids.ndim != 2
        or ids.shape[1] != K
        or ids.dtype.kind not in "iu"
        or not len(ids)
        or ids.min() < 0
        or ids.max() >= n
        or not np.isfinite(scores).all()
        or ids.shape != scores.shape
        or np.any(np.diff(scores, axis=1) < 0)
        or np.any(np.diff(np.sort(ids.astype(int), axis=1), axis=1) <= 0)
        or scores.min() < -0.0001
        or scores.max() > 2 * N + 0.0001
    ):
        raise ValueError("Malformed results")


def direct(q, x, p, step=128):
    """Inputs have already been normalized. Match the fixed blocked float reader."""
    if (
        q.shape != (N, D)
        or x.ndim != 2
        or x.shape[1] != D
        or q.dtype != np.float32
        or x.dtype != np.float32
        or not 1 <= step <= 65535
    ):
        raise ValueError("Check direct inputs")
    p = checked_ptr(p, len(x)).astype("i")
    y = np.empty(len(p) - 1, dtype=float)
    op = extension("vertices").dense
    for i in range(0, len(y), step):
        j = min(i + step, len(y))
        z = q @ x[p[i] : p[j]].T
        y[i:j] = op(z, p[i : j + 1] - p[i], False)[0][0]
    if not np.isfinite(y).all():
        raise ValueError("Invalid similarity")
    return y


def sample_check(q, x, p, order, y):
    # Independent multiplication + segmented maxima, using a different block length.
    alt = np.empty(len(p) - 1, dtype=float)
    for a in range(0, len(alt), 71):
        b = min(a + 71, len(alt))
        raw = x[p[a] : p[b]] @ q.T
        best = np.maximum.reduceat(raw, p[a:b] - p[a], axis=0)
        alt[a:b] = best.sum(axis=1, dtype=float)
    top = np.argsort(-alt, kind="stable")[:K]
    delta = float(np.max(np.abs(y - alt)))
    if delta > 1e-4:
        raise ArithmeticError("Unexplained floating arithmetic difference")
    return int(np.array_equal(top, order)), delta
