"""Causal and leave-one-out request records for a single physical address."""

import itertools
from decimal import Decimal, localcontext

import numpy as np

from .native import extension

POWERS = (1, 2, 4, 8, 16, 32)
COUNT = np.array([s.bit_count() for s in range(16)])


def record(probability, count, powers=POWERS, batch=False):
    a = extension("flock").infer(probability, count, np.asarray(powers, float), batch)
    if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ArithmeticError("Unstable probabilities")
    return a


def include(v, odds):
    """Multiply by 1 plus the mark with four square-zero generators."""
    out = list(v)
    for s in range(16):
        for h, x in enumerate(odds):
            if not s & 1 << h:
                out[s | (1 << h)] += x * v[s]
    return out


def remove(v, odds):
    """Triangular inversion can lose precision near the edge of the probability simplex."""
    out = list(v)
    for s in range(1, 16):
        for h, x in enumerate(odds):
            if s & 1 << h:
                out[s] -= x * out[s ^ (1 << h)]
    return out


def accuracy(count, prob, drop):
    """Compare fast division, direct omission and an independent 90-digit reconstruction."""
    with localcontext() as ctx:
        ctx.prec = 90
        a = np.array(count, dtype=float)
        p = np.array(prob, dtype=float)
        if a.shape != (len(p), 4) or not 0 <= drop < len(p):
            raise ValueError("Check input")
        exact = [Decimal(1)] + [Decimal(0)] * 15
        full = [1.0] + [0.0] * 15
        other = full.copy()
        o = p[:, None] * a / (1 - p[:, None])
        for i, v in enumerate(o):
            full = include(full, v)
            if i != drop:
                other = include(other, v)
                # Compare with the exact real polynomial at the same binary64 inputs.
                exact = include(exact, list(map(Decimal.from_float, v)))

        def difference(b):
            return float(
                max(
                    abs(Decimal.from_float(z) - q) / max(q, Decimal(1))
                    for z, q in zip(b, exact, strict=True)
                )
            )

        erased = remove(full, o[drop])
        return dict(
            n=len(p),
            drop=drop,
            negative=sum(int(v < 0) for v in erased),
            divided=difference(erased),
            positive=difference(other),
        )


def exhaustive(count, prob, alpha, exclusive):
    """Enumerate assignments directly on tiny problems. No generating functions."""
    n = len(prob)
    if not 1 <= n <= 7:
        raise ValueError("Enumeration is only for small tests")
    states = np.array(list(itertools.product(range(5), repeat=n)))
    mark = states != 0
    mass = np.column_stack((1 - prob, prob[:, None] * count))
    w = mass[np.arange(n), states].prod(1) * np.power(float(alpha), np.maximum(0, mark.sum(1) - 1))
    if exclusive:
        for i in range(1, 5):
            w[(states == i).sum(1) > 1] = 0.0
    return (w @ mark) / w.sum()
