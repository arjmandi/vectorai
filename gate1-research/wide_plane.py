"""Maximum Euclidean margin over balanced splits of two or four public responses."""

import numpy as np
from contrast_planes import split

PARTITIONS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


def separator(p, q):
    """Closest points of two closed segments in a Hilbert space, via the box KKT cases."""
    u, v, w = p[1] - p[0], q[1] - q[0], q[0] - p[0]
    uu, vv = u @ u, v @ v
    if min(uu, vv) < 1.0e-12:
        raise ValueError("Degenerate segment")
    # Include the unconstrained projection when attainable. Project onto all four edges.
    a, b = np.linalg.lstsq(np.stack([u, -v], axis=1), w, rcond=None)[0]
    feasible = []
    if 0 <= a <= 1 and 0 <= b <= 1:
        feasible.append((a, b))
    for k in (0.0, 1.0):
        feasible.append((k, max(0.0, min(1.0, v @ (k * u - w) / vv))))
        feasible.append((max(0.0, min(1.0, u @ (w + k * v) / uu)), k))
    candidates = np.asarray([w + b * v - a * u for a, b in feasible])
    norms = (candidates * candidates).sum(1)
    j = int(np.argmin(norms))
    d = float(np.sqrt(norms[j]))
    if d < 1.0e-9:
        return None
    h = candidates[j] / d
    low = float((p @ h).max())
    high = float((q @ h).min())
    if abs(high - low - d) > max(1.0e-7, 1.0e-6 * d):
        raise ValueError("Ill-conditioned hulls")
    return h, (low + high) * 0.5, (high - low) * 0.5


def wide(x):
    x = np.asarray(x, dtype="f8")
    if x.ndim != 2 or len(x) not in (2, 4) or not np.isfinite(x).all():
        raise ValueError("Expected two or four finite trials")
    if len(x) == 2:
        return split(x)
    best = None
    for a, b in PARTITIONS:
        trial = separator(x[list(a)], x[list(b)])
        if trial is not None and (best is None or trial[2] > best[2]):
            best = trial
    if best is None or best[2] < 5e-8:
        raise ValueError("No balanced separation")
    normal, cut, r = best
    side = x @ normal >= cut
    if side.sum() != 2:
        raise ValueError("Wrong partition")
    return normal, cut, r, side


def path(x, *, target=None, signs=None):
    if (target is None) == (signs is None):
        raise ValueError("Supply the state or the measured signs")
    x = np.asarray(x, dtype="f8")
    if x.ndim != 2 or len(x) not in (2, 4) or not np.isfinite(x).all():
        raise ValueError("Wrong trial shape")
    if target is not None:
        if np.shape(target) != x.shape[1:] or not np.isfinite(target).all():
            raise ValueError("Invalid state")
    elif np.shape(signs) != (len(x).bit_length() - 1,) or not np.isin(signs, [0, 1]).all():
        raise ValueError("Invalid signs")
    keep = np.arange(len(x))
    code = []
    margins = []
    while len(keep) > 1:
        a, b, r, m = wide(x[keep])
        bit = int(a @ target >= b) if target is not None else int(signs[len(code)])
        keep = keep[m == bit]
        margins.append(float(r))
        code.append(bit)
    return int(keep[0]), code, margins
