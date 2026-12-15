"""Log-time quadrature for one common patience scale, including all log gradients."""

from dataclasses import dataclass

import numpy as np

from .native import extension


@dataclass
class Integral:
    probability: np.ndarray
    gradient: np.ndarray
    left: np.ndarray
    right: np.ndarray
    step: np.ndarray
    full: np.ndarray
    nodes: np.ndarray
    shared: np.ndarray
    degree: np.ndarray
    weak: np.ndarray
    strong: np.ndarray
    lower: np.ndarray


def field(z, words, required, patience=512.0, tolerance=1e-6, mode="shared", spacing=0.0):
    """Normalized survival and all log gradients, positives first in each row.

    A user-specified spacing is a resolution experiment without the default
    accuracy guarantee. Error estimates are for exact arithmetic.
    """
    s, c = np.asarray(z, "d"), np.asarray(words)
    if (
        s.ndim != 2
        or c.shape != s.shape
        or not s.size
        or c.dtype.kind not in "ui"
        or c.min() < 1
        or c.max() > 10**8
        or not isinstance(required, (int, np.integer))
        or isinstance(required, bool)
        or mode not in ("full", "stop", "shared")
    ):
        raise ValueError("Check group shape, costs and evaluation mode")
    a, b, u = extension("patience").run(
        s, c, required, patience, tolerance, ("full", "stop", "shared").index(mode), spacing
    )
    return Integral(a, b, *u.T)
