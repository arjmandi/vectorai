"""A whole-book score field, represented only in the dimension of its word features."""

from dataclasses import dataclass

import numpy as np

TIMES = (0.25, 1.0, 4.0, 16.0, 64.0, 256.0)


@dataclass
class Heat:
    modes: np.ndarray
    rates: np.ndarray
    scale: float

    @classmethod
    def from_rows(cls, source):
        d = np.asarray(source, "d")
        if d.ndim != 2 or not d.size or not np.isfinite(d).all():
            raise ValueError("Check passage matrix")
        values, u = np.linalg.eigh(d.T @ d)
        if values[-1] <= 0.0:
            raise ValueError("No nonzero passage signal")
        return cls(u[:, ::-1].copy(), np.maximum(values[::-1], 0.0) / values[-1], float(values[-1]))

    def filters(self, times=TIMES):
        r = self.rates
        if not len(times) or not np.isfinite(times).all() or min(times) < 0:
            raise ValueError("Invalid observations")
        coords = np.arange(len(r))
        active = {"static": np.ones_like(r), "step": 1.0 - r}
        for k in (1, 4, 16):
            if k < len(r):
                active[f"drop{k}"] = (coords >= k).astype(float)
        for reg in (0.01, 0.1):
            # Weight both sides by the inverse square root of the same regularized
            # covariance, without a second per-row norm.
            active[f"inverse{reg:g}"] = reg / (reg + r)
        active.update({f"heat{t:g}": np.exp(-t * r) for t in times})
        return active

    def queries(self, x, times=TIMES):
        r = np.asarray(x, "d")
        if r.ndim != 2 or r.shape[1] != len(self.rates) or not np.isfinite(r).all():
            raise ValueError("Check probe")
        coeff = r @ self.modes
        return {k: (coeff * w) @ self.modes.T for k, w in self.filters(times).items()}

    def score(self, d, q, times=TIMES):
        raw = np.asarray(d, "d")
        return {k: z @ raw.T for k, z in self.queries(q, times).items()}

    def score_fast(self, d, q):
        # Eigensystem and exponentials remain float64. The final product
        # follows the float32 retrieval features.
        a = self.queries(q)
        probes = np.vstack(list(a.values())).astype("f")
        table = probes @ np.asarray(d, "f").T
        return dict(zip(a, np.split(table, len(a)), strict=True))


def evolve(d, q, time, steps):
    """Direct explicit Euler on the passage field. A diagnostic path only."""
    a = np.asarray(d, "d")
    y = np.asarray(q, "d") @ a.T
    scale = np.linalg.norm(a, ord=2) ** 2
    if not (type(steps) is int and steps >= 1 and 0 <= time <= steps and scale > 0):
        raise ValueError("Require a nonnegative contraction step")
    b = time / steps / scale
    for _ in range(steps):
        y -= b * ((y @ a) @ a.T)
    return y
