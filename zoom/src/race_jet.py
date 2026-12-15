"""Choose a rate-moment approximation by proven error, then fall back to a grid."""

from dataclasses import dataclass

import numpy as np

from .native import extension
from .patience import field


@dataclass
class Jet:
    probability: np.ndarray
    gradient: np.ndarray
    degree: np.ndarray
    error_bound: np.ndarray
    jensen: np.ndarray
    effective: np.ndarray
    largest: np.ndarray
    variance: np.ndarray
    nodes: np.ndarray


def moments(z, words, required, patience=512.0, tolerance=1e-6, fixed=None):
    """Fixed degrees are uncontrolled diagnostics. A degree of -1 indicates fallback.

    With fixed=None, all rows are computed to the analytic target using one of
    two methods. A fixed method may return NaNs if its probability is invalid.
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
        or fixed is not None
        and (type(fixed) is not int or not 0 <= fixed <= 9)
    ):
        raise ValueError("Check shape and method")
    p, g, v = extension("race_moments").run(
        s, c, required, patience, tolerance, -1 if fixed is None else fixed
    )
    need = v[:, 0] < 0
    nodes = np.zeros(len(s), "i")
    if fixed is None and need.any():
        fallback = field(s[need], c[need], required, patience, tolerance)
        p[need] = fallback.probability
        g[need] = fallback.gradient
        nodes[need] = fallback.nodes.astype("i")
    return Jet(p, g, *v.T, nodes)
