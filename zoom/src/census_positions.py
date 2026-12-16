"""An address-valued reader. Outputs may include equal strings at different locations."""

import numpy as np

from .census import Panel
from .native import extension


def positions(scores, minimum=0.2, dense=False, translate=True, maximum=4000000):
    data = extension("census_positions").table(
        np.ascontiguousarray(scores, "d"), minimum, dense, translate, maximum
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


def generate(name, n):
    if not 1 <= n <= 1000000:
        raise ValueError("Check synthetic size")
    if name == "equal":
        return np.zeros((n, 2))
    if name == "random":
        return np.random.default_rng(85513 + n).standard_normal((n, 2))
    if name == "peaks":
        s = np.full((n, 2), -28.0)
        s[np.linspace(0, n - 1, 6, dtype=int), :] = 13.0
        return s
    if name in ("rising", "perturbed"):
        size = 1 << (n - 1).bit_length()
        x = np.arange(n, dtype=float) / (size * size)
        v = np.column_stack([-x, x])
        if name == "perturbed":
            v[-1, 0] -= 0.25 / (size * size)
        return v
    raise ValueError("Unknown field")
