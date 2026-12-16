"""Common convex interpolation of the contributions to every count class."""

import numpy as np

from .census import Panel
from .census_compact import changed
from .native import extension


def omitted(scores):
    return extension("chord").omitted(np.ascontiguousarray(scores, "d"))


def chord(scores, minimum=0.2, transfer=True, maximum=4000000):
    data = extension("chord").table(np.ascontiguousarray(scores, "d"), minimum, transfer, maximum)
    return Panel(
        data.pop("spans"),
        data.pop("conditional"),
        data.pop("logz"),
        minimum,
        data.pop("bound"),
        data.pop("cutoff"),
        data,
    )


def field(kind, n):
    if kind == "concave":
        if not 1 <= n <= 1000000:
            raise ValueError("Check synthetic size")
        unit = 1 << (n - 1).bit_length()
        x = np.arange(n, dtype=float) / unit
        return -np.column_stack((x * x, x[::-1] * x[::-1]))
    return changed(kind, n)
