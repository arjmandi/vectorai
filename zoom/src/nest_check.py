"""Independent validation of the primal three-view schedule in probability space."""

import numpy as np


def verify(p, q, w, c, z, caps):
    if (z.views[:-1] & ~z.views[1:]).any() or np.any(z.views @ c > caps):
        raise ArithmeticError("Infeasible")
    # Independent state pass on the original chain in unscaled probability units.
    # States for zero with no prior requirement, zero after a requirement, and one.
    a, b = p.astype(np.longdouble), q.astype(np.longdouble)
    rows = []
    for keep in z.views:
        empty = np.ones(len(w), dtype=np.longdouble)
        zero = np.zeros_like(empty)
        one = np.zeros_like(empty)
        for u, v, ok in zip(a, b, keep, strict=True):
            empty, zero, one = (
                empty * (1 - u),
                zero * (1 - u) + one * (1 - v),
                ((empty + zero) * u + one * v) * ok,
            )
        support = (one + zero) / np.where(empty < 1, 1 - empty, 1)
        rows.append(support @ w)
    drift = abs(float(sum(rows)) - z.value)
    if drift > 1e-8:
        raise ArithmeticError("Primal value discrepancy")
    return drift
