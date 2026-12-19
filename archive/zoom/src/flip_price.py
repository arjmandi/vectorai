"""Integrate the gradient of expected discounted rank by counting threshold crossings."""

import numpy as np

from .discount_curve import discounts
from .native import extension
from .review_gradient import prepare


def crossing(full, a, b, k=10, *, at=None):
    """All diagonal integrals, or the gradient at an arbitrary common input vector."""
    p, u, v = prepare(full, a, b)
    if at is None:
        x = np.empty(0)
    else:
        x = np.asarray(at, dtype=float)
        if x.shape != (p.shape[1],) or not np.all((0 <= x) & (x <= 1)):
            raise ValueError("Check opening probabilities")
    out = extension("flip_price").all(p, u, v, discounts(k), x)
    if not np.isfinite(out).all() or np.min(out) < -2e-10 or np.max(out - p) > 2e-10:
        raise ArithmeticError("Invalid integrated marginal value")
    return out
