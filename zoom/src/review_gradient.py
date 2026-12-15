"""Price any candidate's effect on discounted relevance before observing its logits."""

from operator import index

import numpy as np

from .discount_curve import discounts, law
from .native import extension


def prepare(full, a, b):
    f = np.asarray(full, dtype=float)
    if f.ndim != 2:
        raise ValueError("Prior needs a final outside column")
    p = f[:, :-1]
    u, v = law(p, f, a, b)
    return p, u, v


def evaluate(full, a, b, points, k=10):
    """Expected utility and all partial derivatives at arbitrary independent opening rates."""
    p, u, v = prepare(full, a, b)
    z = np.asarray(points, float)
    if z.ndim != 2 or len(z) == 0 or z.shape[1] != p.shape[1] or not ((z >= 0) & (z <= 1)).all():
        raise ValueError("Opening rates must lie in the unit cube")
    y, g = extension("review_gradient").all(p, u, v, z, discounts(k))
    if (
        not np.isfinite(y).all()
        or not np.isfinite(g).all()
        or np.min(g) < -2.0e-10
        or np.max(g) > 1 + 2.0e-10
        or np.max(y) > 1 + 2.0e-10
    ):
        raise ArithmeticError("Invalid expected ranking or derivative")
    return y, g


def diagonal(full, a, b, count=None, k=10):
    """Gauss integration on the common opening probability. ceil(m/2) is exact."""
    width = np.shape(full)[1] - 1
    r = (width + 1) // 2 if count is None else index(count)
    if not 1 <= r <= 256 or isinstance(count, (bool, np.bool_)):
        raise ValueError("Check quadrature order")
    nodes, w = np.polynomial.legendre.leggauss(r)
    pts = np.broadcast_to((1 + nodes[:, None]) * 0.5, (r, width))
    _, g = evaluate(full, a, b, pts, k)
    return np.einsum("brm,r->bm", g, 0.5 * w)


def opening(full, a, b, k=10):
    """Closed-form value of one observation when all rivals are currently deterministic.

    The hinge on the other side of a threshold has the same Jensen gap.
    This permits a nonnegative direct expression even with singular observations.
    """
    p, u, v = prepare(full, a, b)
    n, m = p.shape
    d = discounts(k)
    cut = d - np.r_[d[1:], 0.0]
    score = np.empty((n, m))
    for j in range(0, n, 128):
        r = slice(j, j + 128)
        x = p[r]
        who = np.argsort(-x, axis=-1, kind="stable")
        rank = np.argsort(who, axis=-1)
        vals = np.take_along_axis(x, who, axis=1)
        vals = np.pad(vals, ((0, 0), (0, max(0, k + 1 - m))))
        base = np.arange(k)
        other = base + (rank[..., None] <= base)
        rivals = vals[np.arange(len(x))[:, None, None], other]
        gap = x[:, :, None, None] * v[r, :, None, :] - rivals[..., None] * u[r, :, None, :]
        options = np.maximum(np.where((x[..., None] >= rivals)[..., None], -gap, gap), 0.0)
        score[r] = options.sum(-1) @ cut
    return score
