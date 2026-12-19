"""Hold the individual expected shares fixed while introducing complementary sources."""

from dataclasses import dataclass

import numpy as np

from .coalition import Distribution
from .native import extension

METHODS = ("quarter", "unit", "accelerated", "binary", "binary_history")
COLUMNS = (
    "steps",
    "calls",
    "rejected",
    "l1",
    "maximum",
    "coarse",
    "bound",
    "drop",
    "kl",
    "violation",
)


def charges(law):
    """Combine the known mass of each fixed-size product law. Sum of masses times size equals total share."""
    a = law.counts[:, 1:, 1:] / np.arange(1, 5)[None, :, None]
    return np.einsum("qth,qtl->qlh", a, law.topic[:, 1:])


def validate(law, direct):
    if (
        not np.array_equal(law.counts, direct.counts)
        or law.share.shape != direct.share.shape
        or not np.isfinite(direct.share).all()
        or not (direct.share > 0).all()
        or not np.isfinite(law.w).all()
        or law.w.min() < 1.0e-34
        or law.w.max() > 1e8
    ):
        raise ValueError(
            "Both laws need the same counts, positive weights and positive expected coverage"
        )


@dataclass
class Projection:
    delta: np.ndarray
    achieved: np.ndarray
    report: dict

    def apply(self, law, target, locked=True):
        """The linear reward can always be calculated from the supplied targets exactly."""
        validate(law, target)
        v = law.w * np.exp(self.delta[:, None, :] - self.delta.max(1)[:, None, None])
        v = v / v.max(axis=2, keepdims=True)
        forecast = Distribution.from_components(v, law.counts, law.topic)
        if not np.allclose(forecast.share, self.achieved, rtol=1.0e-9, atol=1.0e-12):
            raise ArithmeticError("Inconsistent terminal state")
        if locked:
            forecast.share = target.share.copy()
        return forecast


def integrate(law, target, method="accelerated", limit=1024, tol=1e-5, refine=True):
    validate(law, target)
    if type(limit) is not int or method not in METHODS or not np.isfinite(tol) or tol < 0:
        raise ValueError("Check integration rule")
    x, m, report = extension("balance").run(
        law.w, charges(law), target.share, METHODS.index(method), limit, tol, refine
    )
    if not np.isfinite(report).all() or not np.isfinite(x).all() or not np.isfinite(m).all():
        raise ArithmeticError("Nonfinite projection")
    return Projection(x, m, dict(zip(COLUMNS, report.T, strict=True)))
