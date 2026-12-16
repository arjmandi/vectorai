"""Causal calls in increasing view order. The score for the third reply is never a feature."""

from dataclasses import dataclass

import numpy as np

from .jury import choose, potential
from .surplus import ALL, CUTS, MIDDLE, OPTIONS, PRICES, ROOTS, SKIP, STOP, price, resolve

FIXED = ("single", "pair", "difference")


@dataclass
class Reply:
    estimate: np.ndarray
    # The first response provides opening decisions. Only the second provides the last price.
    known: np.ndarray | None = None
    lines: np.ndarray | None = None
    cut: np.ndarray | None = None
    threshold: np.ndarray | None = None


def opening(reply, method, p):
    x = reply.estimate
    if x.ndim != 1 or not np.isfinite(x).all() or method not in ROOTS or p not in PRICES:
        raise ValueError("Check opening method")
    if method == "jump":
        if reply.known.shape != x.shape or reply.known.dtype != bool:
            raise ValueError("Missing abstention signal")
        return np.where(reply.known, STOP, SKIP)
    if method == "threshold":
        if (
            reply.cut.shape != (len(x), 2)
            or not np.isfinite(reply.cut).all()
            or np.any(~np.isin(reply.cut[:, 1], [STOP, SKIP, MIDDLE, ALL]))
        ):
            raise ValueError("Check threshold rule")
        return np.where(x < reply.cut[:, 0], reply.cut[:, 1], STOP).astype(int)
    if reply.lines.shape != (len(x), OPTIONS, 2):
        raise ValueError("Missing first-observation forecasts")
    return price(reply.lines, p, method)


def route(n, method, p, request):
    if n <= 0:
        raise ValueError("No requests")
    plan = np.zeros(n, "i")
    third = np.zeros(n, bool)
    scores = np.full((n, 3), np.nan)
    display = np.full((n, 3), -1, "i")
    for step in range(3):
        ii = (
            np.arange(n)
            if step == 0
            else np.flatnonzero(plan >= MIDDLE)
            if step == 1
            else np.flatnonzero(third)
        )
        if not len(ii):
            continue
        reply = request(step, ii)
        if reply.estimate.shape != (len(ii),):
            raise ValueError("Mismatched purchased answers")
        scores[ii, step] = reply.estimate
        if not np.isfinite(reply.estimate).all():
            raise ValueError("Missing score")
        display[ii, step] = resolve(scores[ii], np.isfinite(scores[ii]))
        if step == 0:
            plan = opening(reply, method, p)
            third = (plan == ALL) | (plan == SKIP)
        if step == 1:
            if reply.threshold.shape != (len(ii),) or not np.isfinite(reply.threshold).all():
                raise ValueError("Invalid final threshold")
            active = plan[ii] >= 4
            j = ii[active]
            third[j] = reply.threshold[active] > CUTS[plan[j] - 4]
    return display, plan


def fixed(raw, order, mask):
    """All prefix choices on the paid subset. Ties follow the original scoring convention."""
    m = len(order[0])
    if not 0 < mask < 1 << m or m not in (3, 4):
        raise ValueError("Check fixed plan")
    n = len(raw["empty"])
    out = {k: np.full((n, len(order), m), -1, "i") for k in FIXED}
    for t in range(m):
        if not (mask >> t) & 1:
            continue
        ids = np.flatnonzero((mask >> np.arange(t + 1)) & 1)
        cols = order[:, ids]
        d = raw["empty"][:, cols]
        v = np.where(d, 0, np.clip(raw["single"][:, cols], 0, 1))
        if len(ids) == 1:
            for k in FIXED:
                out[k][:, :, t] = t
            continue
        selector = (slice(None), cols[:, :, None], cols[:, None, :])
        both = raw["pair"][selector]
        y = raw["change"][selector]
        if not np.isfinite(both).all() or not np.isfinite(y).all():
            raise ArithmeticError("Unpurchased or unavailable comparison")
        pair = np.where(d, 0, np.clip(both.sum(-1) / (len(ids) - 1), 0, 1))
        for k, q in zip(FIXED, (v, pair, potential(y)), strict=True):
            out[k][:, :, t] = ids[choose(q)]
    return out


def validate(display):
    if display.ndim != 3 or display.dtype.kind != "i" or not display.size:
        raise ValueError("Invalid display archive")
    asked = display >= 0
    if (
        (display < -1).any()
        or np.any(display > np.arange(display.shape[2]))
        or not asked.any(2).all()
    ):
        raise ValueError("Displayed an answer from the future")
    ok = np.take_along_axis(asked, np.maximum(display, 0), 2)
    if np.any(asked & ~ok):
        raise ValueError("Displayed an unpurchased answer")
    return asked
