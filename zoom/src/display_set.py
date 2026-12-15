"""Choose an explanation for a fixed posterior. Infer all roles from the distribution."""

import numpy as np

from .native import extension

COLUMNS = (
    "value",
    "upper",
    "initial",
    "root",
    "retained",
    "nodes",
    "leaves",
    "bounds",
    "skipped",
    "swaps",
    "trials",
)
MODES = ("suffix", "frontier", "ideal")


def price(cuts, alpha):
    if (
        len(cuts) < 1
        or max(cuts) > 12
        or min(cuts) < 1
        or not np.isfinite(alpha)
        or not 0 <= alpha <= 100
        or np.asarray(cuts).dtype.kind not in "iu"
        or np.any(np.diff(np.asarray(cuts, dtype=int)) <= 0)
    ):
        raise ValueError("Check screen definitions")
    return alpha * (np.arange(cuts[-1])[:, None] < np.array(cuts)).mean(1)


def solve(
    law,
    alpha=0.5,
    cuts=(1, 3, 5, 8),
    mode="ideal",
    budget=16384,
    tol=1e-11,
    swaps=False,
    only=False,
):
    if (
        mode not in MODES
        or type(budget) is not int
        or not 0 <= budget <= 50_000_000
        or not np.isfinite(tol)
        or tol < 0
    ):
        raise ValueError("Bad search configuration")
    if (
        not np.isfinite(law.share).all()
        or np.min(law.share) < 0
        or not np.isfinite(law.complete).all()
        or np.min(law.complete) < 0
        or not np.isfinite(law.w).all()
        or np.min(law.w) < 0
    ):
        raise ValueError("Nonnegative finite coefficients required")
    solution, summary = extension("display_set").optimize(
        law.share,
        law.w,
        law.complete,
        price(cuts, alpha),
        MODES.index(mode),
        budget,
        tol,
        swaps,
        only,
    )
    if not np.isfinite(summary).all():
        raise ArithmeticError("Nonfinite utilities")
    return solution, dict(zip(COLUMNS, summary.T, strict=True))


def prefix(seq, tail):
    """Keep the original order of every distinct candidate outside the returned display."""
    n, p = tail.shape
    if (
        seq.ndim != 2
        or seq.shape[0] != n
        or seq.shape[1] > p
        or np.min(seq) < 0
        or np.max(seq) >= p
        or seq.dtype.kind not in "iu"
        or tail.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid address positions")
    if np.any(np.diff(np.sort(seq, axis=1), axis=1) == 0) or not np.all(
        np.sort(tail, axis=1) == np.arange(p)
    ):
        raise ValueError("Orders must be distinct")
    keep = np.ones((n, p), bool)
    rows = np.arange(n)[:, None]
    keep[rows, seq] = False
    return np.concatenate([seq, tail[keep[rows, tail]].reshape(n, p - seq.shape[1])], axis=1)
