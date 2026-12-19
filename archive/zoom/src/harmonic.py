"""Price all candidate observations from a common scalar likelihood table."""

import numpy as np

from .brush import basis, gauss
from .conserve import matrix
from .conserve_curve import Teacher, theta
from .discount_curve import discounts
from .native import extension


class Sweep:
    """One reusable set of Fourier factors per law, width and discount profile."""

    def __init__(self, width, a, b, times, k=10, *, weights=None):
        if type(width) is not int or not 1 <= width <= 64:
            raise ValueError("Check number of sites")
        self.width = width
        self.times = np.asarray(times, dtype=float).copy()
        self.reduce = weights is not None
        w = np.empty(0) if not self.reduce else np.asarray(weights, dtype=float)
        if self.reduce and (not w.size or w.shape != self.times.shape):
            raise ValueError("Need one weight per time")
        self.solver = extension("harmonic").Solver(width, a, b, discounts(k), self.times, w)

    def __call__(self, p):
        prior = matrix(p, self.width)
        ans = self.solver.compute(prior)
        if (
            not np.isfinite(ans).all()
            or np.min(ans) < -1e-10
            or np.max(ans - prior[:, None, :]) > 1e-10
        ):
            raise ArithmeticError("Invalid computed derivative")
        return ans[:, 0, :] if self.reduce else ans


class Prices(Sweep):
    def __init__(self, width, a, b, count=None, k=10):
        if type(width) is not int or not 1 <= width <= 64:
            raise ValueError("Check number of sites")
        r = (width + 1) // 2 if count is None else count
        if type(r) is not int or not 1 <= r <= 512:
            raise ValueError("Check number of quadrature nodes")
        nodes, w = gauss(r)
        super().__init__(width, a, b, nodes, k, weights=w)
        self.count = r
        self.tv = float(np.maximum(np.asarray(b, float) - np.asarray(a, float), 0).sum())
        self.loss = basis_bound(width, r)

    def radius(self, p):
        return matrix(p, self.width) * self.tv * self.loss[-1]


class Curves(Sweep):
    def __init__(self, width, a, b, k=10):
        if type(width) is not int or not 1 <= width <= 64:
            raise ValueError("Check number of sites")
        times = (1.0 + np.cos(theta(width))) * 0.5
        super().__init__(width, a, b, times, k)

    def __call__(self, p):
        return Teacher.from_samples(super().__call__(p))


def basis_bound(m, count):
    """Absolute per-unit integral error for coefficients within [0,1] at each degree."""
    t, w = gauss(count)
    error = np.zeros(m)
    for d in range(2 * count, m):
        delta = w @ basis(t, d + 1) - 1 / (d + 1)
        error[d] = max(np.maximum(delta, 0.0).sum(), np.maximum(-delta, 0.0).sum())
    return np.maximum.accumulate(error)
