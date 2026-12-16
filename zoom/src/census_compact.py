"""Shortening, affine prefix and endpoint-deficit certificates for an address field."""

import numpy as np

from .census import Panel
from .census_positions import generate
from .native import extension


def compact(scores, minimum=0.2, defects=True, maximum=4000000):
    data = extension("census_compact").table(
        np.ascontiguousarray(scores, "d"), minimum, defects, maximum
    )
    return Panel(
        data.pop("spans"),
        data.pop("conditional"),
        data.pop("logz"),
        minimum,
        data.pop("bound"),
        data.pop("cutoff"),
        data,
    )


def changed(kind, n):
    if kind in ("middle", "early", "unequal"):
        s = generate("rising", n)
        if kind == "unequal":
            s[:, 0] *= 2.0
        elif n > 1:
            i = 1 if kind == "early" else n // 2
            s[i, 0] -= 0.25 / (1 << (n - 1).bit_length()) ** 2
        return s
    return generate(kind, n)


def counts(n, kind):
    if n < 2 or kind not in ("rising", "equal", "early", "perturbed", "middle", "unequal"):
        raise ValueError("Check count family")
    full = n * (n + 1) // 2
    if kind == "equal":
        return n, 1, 1
    if kind == "rising":
        return full, n, n
    if kind == "unequal":
        return full, full, full
    k = {"perturbed": n - 1, "early": 1, "middle": n // 2}[kind]
    return full, full - k * (k - 1) // 2, n + (n - k) * k
