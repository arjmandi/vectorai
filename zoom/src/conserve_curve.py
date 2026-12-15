"""Independent polynomial truth and continuous error on intervals.

For analysis only. The reader never gets these exact per-site labels at runtime.
"""

from dataclasses import dataclass

import numpy as np
from numpy.polynomial import chebyshev as cheb

from .brush import gauss
from .review_gradient import evaluate


@dataclass(frozen=True)
class Teacher:
    g: np.ndarray  # (batch, site, coefficient) in a Chebyshev basis
    z: np.ndarray

    @classmethod
    def from_samples(cls, values):
        """Samples ordered from high to low t at the interior cosine grid."""
        y = np.asarray(values, float)
        if y.ndim != 3 or not y.size or not np.isfinite(y).all():
            raise ValueError("Check polynomial samples")
        m = y.shape[1]
        weights = 2.0 / m * np.cos(theta(m)[:, None] * np.arange(m))
        weights[:, 0] *= 0.5
        g = y.transpose(0, 2, 1) @ weights
        z = cheb.chebint(g, axis=2, lbnd=-1, scl=0.5)
        # chebint trims an identically zero constant polynomial to one zero.
        if z.shape[-1] == 1 and m == 1:
            z = np.zeros((*g.shape[:2], 2))
        return cls(g, z)

    @classmethod
    def from_law(cls, p, a, b, k=10):
        m = p.shape[1] - 1
        t = 0.5 * (1 + np.cos(theta(m)))
        _, y = evaluate(p, a, b, np.broadcast_to(t[:, None], (m, m)), k)
        return cls.from_samples(y)

    def read(self, times):
        x = np.asarray(times, float)
        if x.ndim != 1 or not x.size or not np.all((0 <= x) & (x <= 1)):
            raise ValueError("Check time interval")
        basis = cheb.chebvander(2.0 * x - 1.0, self.g.shape[-1])
        g = basis[:, :-1] @ self.g.transpose(0, 2, 1)
        z = basis @ self.z.transpose(0, 2, 1)
        return g, z


def theta(m):
    return (np.arange(m) + 0.5) * (np.pi / m)


def grid(n, degree=31):
    """Integrate products of polynomials through degree 2*degree on each cell."""
    if type(n) is not int or n < 1:
        raise ValueError("Check interval count")
    x, w = gauss(degree + 1)
    return (np.arange(n)[:, None] + x).ravel() / n, np.tile(w, n) / n


def energy(predict, actual, weights):
    """Integrated squared vector error per row. No averaging over sites."""
    err = np.square(predict - actual)
    return np.einsum("ntm,t->n", err, weights)
