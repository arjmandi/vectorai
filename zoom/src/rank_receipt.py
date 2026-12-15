"""Nested numerical enclosures with a causal, budget-checked allocation rule."""

from dataclasses import dataclass

import numpy as np

from .discount_curve import discounts
from .native import extension
from .rank_bracket import SPLITS
from .review_gradient import prepare


@dataclass
class Work:
    paid: np.ndarray
    first: np.ndarray
    initial: np.ndarray
    cells: np.ndarray
    visits: np.ndarray
    passes: np.ndarray
    exact: np.ndarray
    critical: np.ndarray
    rounds: np.ndarray
    events: np.ndarray


def allocate(
    full,
    a,
    b,
    fee,
    budget,
    *,
    block=50,
    scheme="impact",
    start=64,
    factor=4,
    stop=2048,
    proposal=None,
    k=10,
    power=0.5,
    reuse=True,
    pad=2.0e-12,
):
    p, u, v = prepare(full, a, b)
    cost = np.asarray(fee)
    n, m = p.shape
    cap = np.asarray(budget)
    if (
        type(block) is not int
        or block < 1
        or type(reuse) is not bool
        or any(type(t) is not int for t in (start, factor, stop))
        or scheme not in SPLITS
        or power not in (0.0, 0.5, 1.0, 1.5)
        or cost.shape != (n, m)
        or cost.dtype.kind not in "iu"
        or cap.dtype.kind not in "iu"
        or cap.shape != ((n + block - 1) // block,)
        or (cost <= 0).any()
        or cap.min() < 0
        or int(cost.max()) * m * min(block, n) >= 2**62
        or int(cap.max()) >= 2**62
        or not np.isfinite(pad)
        or pad < 0.0
    ):
        raise ValueError("Check grouping, prices, caps or tariff")
    w = np.empty(0)
    if proposal is not None:
        w = np.asarray(proposal, dtype=float)
        if w.shape != cost.shape or not np.isfinite(w).all():
            raise ValueError("Invalid proposal")
    paid, cold, work = extension("rank_receipt").all(
        p,
        u,
        v,
        discounts(k),
        cost,
        cost**power,
        cap,
        block,
        SPLITS.index(scheme),
        start,
        factor,
        stop,
        reuse,
        w,
        pad,
    )
    if (np.add.reduceat((paid * cost).sum(1), np.arange(0, n, block)) > cap).any():
        raise ArithmeticError("Exceeded offered budget")
    if (work[:, 1] > work[:, 2]).any() or (reuse and (work[:, 1] > work[:, 7]).any()):
        raise ArithmeticError("Incorrect reuse count")
    return Work(paid, cold, *work.T)
