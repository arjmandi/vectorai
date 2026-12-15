"""Repeat a projection from its latest conditional laws if its original quota ran out."""

import numpy as np

from .balance import COLUMNS, Projection, charges, integrate, validate
from .coalition import Distribution
from .native import extension


def doubling(law, target, limit=128, tol=1.0e-5):
    validate(law, target)
    if (
        type(limit) is not int
        or limit < 1
        or limit & (limit - 1)
        or not np.isfinite(tol)
        or tol < 0
    ):
        raise ValueError("Check dyadic schedule")
    x, m, report = extension("balance_sample").checkpoint(
        law.w, charges(law), target.share, limit, tol
    )
    return Projection(x, m, dict(zip(COLUMNS, report.T, strict=True)))


def sub(law, ix):
    return Distribution.from_components(law.w[ix], law.counts[ix], law.topic[ix])


def repair(law, target, result, tol=1.0e-5):
    mask = result.report["bound"] > tol
    if not mask.any():
        return result, 0
    prev = Projection(result.delta[mask], result.achieved[mask], {})
    labels = sub(target, mask)
    start = prev.apply(sub(law, mask), labels, False)
    refit = integrate(start, labels, "accelerated", 1024, tol)
    report = {k: v.copy() for k, v in result.report.items()}
    for key in report:
        if key in ("calls", "steps", "rejected", "drop"):
            report[key][mask] += refit.report[key]
        elif key == "violation":
            report[key][mask] = np.maximum(report[key][mask], refit.report[key])
        else:
            report[key][mask] = refit.report[key]
    delta = result.delta.copy()
    delta[mask] += refit.delta
    achieved = result.achieved.copy()
    achieved[mask] = refit.achieved
    return Projection(delta, achieved, report), int(mask.sum())
