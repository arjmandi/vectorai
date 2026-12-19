"""Question-conditioned profiles on a common fractional word grid."""

import numpy as np

from .fable_encoder import unit
from .grove import DIM, SCALES
from .guten import check

RAW = dict(one=1, two=2, four=4, eight=8)
PLANES = dict(sign=1, plus=1, double=2, fine=4)
STORED = (*RAW, *PLANES)
FITTED = (*STORED, "shuffled")
METHODS = (*FITTED, "transfer")
PERM = (3, 7, 1, 6, 0, 4, 2, 5)
TEMP = 0.05


def distribution(a):
    w = np.exp((a - a.max(-1, keepdims=True)) / TEMP)
    return w / w.sum(-1, keepdims=True)


def profile(directions, request):
    """The 32 candidates are isolated by request. No normalization across requests."""
    n, k, r, d = directions.shape
    check(r in SCALES and d == DIM and n == len(request.count) and k > 0)
    q = unit(request.pooled)
    x = directions.reshape(n, k * r, d).astype("f", copy=False)
    score = (q[:, None] @ x.swapaxes(1, 2)).reshape(n, k, r)
    token = (request.tokens @ x.swapaxes(1, 2)).reshape(n, -1, k, r)
    mask = np.arange(token.shape[1])[None, :] < request.count[:, None]
    check(mask.sum() == request.count.sum() and (request.count > 0).all())
    factor = mask.astype("f") / request.count.astype("f")[:, None]
    mx = (token.max(3) * factor[:, :, None]).sum(1)
    average = (token.mean(3) * factor[:, :, None]).sum(1)
    local = (distribution(token) * factor[:, :, None, None]).sum(1)
    pooled = distribution(score)
    # Replicating the two scalar summaries keeps every resolution's schema identical.
    out = np.stack(
        [
            score,
            pooled,
            local,
            np.broadcast_to(mx[..., None], score.shape),
            np.broadcast_to(average[..., None], score.shape),
        ],
        axis=2,
    )
    return audit(out, r)


def audit(z, r):
    check(z.ndim == 4 and z.shape[2:] == (5, r) and z.dtype == np.float32 and np.isfinite(z).all())
    check((z[:, :, 1:3] >= 0).all() and np.allclose(z[:, :, 1:3].sum(-1), 1, atol=2e-6, rtol=0))
    check((z[:, :, 3:] == z[:, :, 3:, :1]).all() and (z[:, :, 3] + 2e-6 >= z[:, :, 4]).all())
    return z


def select(fields, mode):
    check(mode in METHODS)
    if mode == "shuffled":
        return fields["eight"][..., PERM]
    return fields["plus" if mode == "transfer" else mode]


def density(z):
    p = 0.5 * (z[:, :, 1].astype("d") + z[:, :, 2].astype("d"))
    return p / p.sum(-1, keepdims=True)


def primitive(weights, left, right, address):
    """Integrate a uniformly spread mass per cell, clipping outside its core."""
    n, r = weights.shape
    check(right.shape == left.shape == (n,) and (right > left).all() and r >= 1)
    check(address.shape[0] == n and address.ndim in (1, 2))
    t = address.reshape(n, -1)
    x = r * np.clip(t - left[:, None], 0, (right - left)[:, None]) / (right - left)[:, None]
    j = np.minimum(x.astype(int), r - 1)
    partial = np.zeros((n, r + 1), "d")
    np.cumsum(weights, axis=-1, out=partial[:, 1:])
    i = np.arange(n)[:, None]
    return (partial[i, j] + weights[i, j] * (x - j)).reshape(address.shape)
