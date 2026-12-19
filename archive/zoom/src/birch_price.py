"""Convert a complete fixed prefix experiment to work for heterogeneous networks."""

import numpy as np

from .birch import BASE, SHAPES
from .guten import check


def increments(work):
    """For nested paid sets, each first difference is the cost of the new observation."""
    check(
        work.ndim == 3
        and work.shape[2] == 33
        and work.dtype.kind in "iu"
        and (work[:, :, 0] == 0).all()
    )
    p = np.diff(work.astype("i8"), axis=2)
    check((p >= 1).all() and (p <= 512).all())
    return p


def prior_work(fixed, bill):
    """Group each one-model, one-order, all-prefix comparison and retain its order."""
    check(bill.shape == (60, 30, len(fixed)) and len(set(fixed)) == len(fixed))
    by_key = {k: i for i, k in enumerate(fixed)}
    result = np.full(bill.shape, -1, "i8")
    keys = list(dict.fromkeys(t for t, _ in fixed))
    for k in keys:
        for stem in ["original", "prior"] if k == "dense" else ["fixed"]:
            control = "zero" if k == "dense" else "fixed0"
            columns = [by_key[k, control], *(by_key[k, stem + str(i)] for i in range(1, 33))]
            raw = bill[:, :, columns]
            parts = increments(raw)
            result[:, :, columns[0]] = 0
            result[:, :, columns[1:]] = SHAPES[BASE].work(parts).cumsum(axis=2)
    check((result >= 0).all() and np.array_equal(result == 0, bill == 0))
    return result
