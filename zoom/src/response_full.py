"""Reference operation before any book compression. No attention matrix is stored."""

import numpy as np

from .response_audit import check


def mean(x, boundary):
    check(x.ndim == 2 and boundary[0] == 0 and boundary[-1] == len(x))
    check(x.dtype == np.float64 and np.min(np.diff(boundary)) > 0)
    return np.add.reduceat(x, boundary[:-1], axis=0) / np.diff(boundary)[:, None]


def exact(q, k, v, block, normalize_first=False):
    """Two equivalent orders of operations for unmasked virtual attention."""
    check(q.ndim == k.ndim == v.ndim == 2 and q.shape[1] == k.shape[1] and len(k) == len(v))
    check(min(len(q), len(v), block) > 0)
    check(all(x.dtype == np.float64 and np.isfinite(x).all() for x in (q, k, v)))
    response = np.empty((len(q), v.shape[1]), dtype="d")
    mass = np.empty(len(q), dtype="d")
    scale = 1 / np.sqrt(q.shape[1])
    for start in range(0, len(q), block):
        part = slice(start, start + block)
        weight = q[part] @ k.T
        weight *= scale
        peak = weight.max(axis=1)
        weight -= peak[:, None]
        np.exp(weight, out=weight)
        if normalize_first:
            z = np.einsum("ij->i", weight)
            weight /= z[:, None]
            response[part] = weight @ v
        else:
            z = weight.sum(axis=1)
            response[part] = weight @ v
            response[part] /= z[:, None]
        mass[part] = peak + np.log(z) - np.log(len(k))
        del weight
    check(np.isfinite(response).all() and np.isfinite(mass).all())
    return response, mass


def summary(q, request, k, v, ptr, end, block, first):
    check(len(q) == len(k) == ptr[-1] and end[-1] == len(request))
    y, h = exact(request, k, v, block, first)
    u = mean(y, end)
    base = np.add.reduceat(h, end[:-1])
    x, z = exact(q, k, v, block, first)
    result = dict(
        question=u,
        paragraph=mean(x, ptr),
        mass=base,
        energies=np.array([np.sum(y * y), np.sum(x * x), np.sum(h * h), np.sum(z * z)]),
    )
    return result, x, y, h, z


def max_gap(x, y):
    check(x.shape == y.shape and x.dtype == y.dtype == np.float64)
    return float(np.max(np.abs(x - y)))
