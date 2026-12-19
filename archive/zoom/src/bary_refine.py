"""Conservation-preserving updates after directly assigning the common part of a field."""

import numpy as np

from .bary_law import Problem, matrix, project


def anchor(problem):
    if not isinstance(problem, Problem) or np.any(problem.a < 0):
        raise ValueError("This flow requires nonnegative rows")
    first = problem.flow(problem.x0)
    # A true omitted residual already belongs to the cone. Keep the range at its boundary.
    fixed = project(first)
    if np.max(np.abs(fixed - first) / (1.0 + np.abs(first))) > 1.0e-9:
        raise ValueError("First residual cannot be represented as a positive mixture")
    return fixed


def clipped_sum(trial, d, previous, lower, upper, target=None, rounds=55):
    """Metric projection with one affine constraint per column and arbitrary finite lower limits."""
    u, prior, lo, weights = (matrix(x) for x in (trial, previous, lower, d))
    hi = np.asarray(upper, dtype=float)
    if (
        u.shape != prior.shape
        or u.shape != lo.shape
        or u.shape != hi.shape
        or weights.shape != (len(u), 1)
        or np.min(weights) <= 0
        or not isinstance(rounds, int)
        or rounds < 1
        or not np.all(lo <= hi)
        or np.any(prior < lo - 2e-12 * (1 + np.abs(lo)))
        or np.any(prior > hi + 2e-12 * (1 + np.abs(hi)))
    ):
        raise ValueError("A feasible initial column and a positive metric are required")
    total = weights.T @ prior
    if target is not None:
        totals = matrix(target)
        if totals.shape != total.shape or np.any(
            np.abs(totals - total) > 1e-10 * (1 + weights.T @ np.abs(prior))
        ):
            raise ValueError("Starting point does not satisfy the requested totals")
        total = totals
    diff = prior - u
    left = diff.min(axis=0, keepdims=True)
    right = diff.max(axis=0, keepdims=True)
    for _ in range(rounds):
        mid = 0.5 * (left + right)
        high = weights.T @ np.clip(u + mid, lo, hi) >= total
        right = np.where(high, mid, right)
        left = np.where(high, left, mid)
    return np.clip(u + 0.5 * (left + right), lo, hi)


def floor(z, rule):
    a = z[:, :1]
    absolute = np.abs(z[:, 1:]).max(axis=1, keepdims=True)
    if rule == "frozen":
        return a
    if rule in ("fixed", "moving"):
        return (a + absolute) * 0.5
    raise ValueError("Unknown conservation scheme")


def limits(z, rule):
    f = floor(z, rule)
    hi = np.broadcast_to(f, z.shape).copy()
    lo = -hi
    hi[:, 0] = np.inf
    lo[:, 0] = f[:, 0]
    return lo, hi


def refine(problem, iterations, rule="fixed", dt=1.0, rounds=55):
    """Yield displacements and include the first, direct redistribution in the count."""
    if (
        not isinstance(iterations, int)
        or iterations < 1
        or not 0 < dt <= 1
        or rule not in ("free", "cone", "frozen", "fixed", "moving")
    ):
        raise ValueError("Invalid refinement request")
    z = anchor(problem)
    d = problem.diagonal
    live = d[:, 0] > 0
    use = rule in ("frozen", "fixed", "moving") and live.any()
    if use:
        lo, hi = limits(z[live], rule)
        totals = d[live].T @ z[live]
    yield z
    for _ in range(1, iterations):
        proposal = z + dt * problem.flow(problem.x0 + z)
        if rule == "cone":
            proposal = project(proposal)
        elif use:
            if rule == "moving":
                lo, hi = limits(z[live], rule)
            proposal[live] = clipped_sum(proposal[live], d[live], z[live], lo, hi, totals, rounds)
        z = proposal
        yield z
