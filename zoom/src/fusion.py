"""Immediate re-inspection costs with several assumptions about a one-site probability."""

from dataclasses import dataclass

import numpy as np

from .beacon import require
from .beacon_field import POWERS, SIZE
from .chime_fit import time_from
from .trail import verify_trace

RULES = ("sum", "time", "lower", "upper", "prior", "min", "max", "mean", "last")
TARGETS = ("sum", "time")
RESOLUTIONS = ("direct", "2", "5", "15")


def mix(p, q, remaining, key):
    """Probability that the winner lies in the remaining set. All columns are paid."""
    require(
        key in RULES
        and p.ndim == 2
        and q.shape == p.shape
        and 1 <= p.shape[1] <= 7
        and remaining.shape == (len(p),)
        and np.all((remaining > 0) & (remaining <= 1))
        and np.all((p > 0) & (p < 1))
        and np.all((q >= 0) & (q <= 1 + 1e-12))
        and np.allclose(p.sum(1) + remaining, 1, rtol=0, atol=1e-10),
        "Incoherent partial information",
    )
    q = np.clip(q, 1e-12, 1 - 1e-12)
    if key == "prior":
        return remaining
    if key == "last":
        return 1 - q[:, -1]
    if key == "upper":
        return 1 - q.max(1)
    if key == "lower":
        return (-np.expm1(-remaining[:, None] * time_from(q, p))).prod(1)
    total = remaining / (remaining + ((1 - p) * q / (1 - q)).sum(1))
    if key == "sum":
        return total
    clock = 1 - np.exp(-remaining * time_from(q, p).min(1))
    if key == "time":
        return clock
    if key == "min":
        return np.minimum(clock, total)
    if key == "max":
        return np.maximum(clock, total)
    return 0.5 * (clock + total)


def prepare(prior, field):
    require(
        prior.shape == field.weights.shape == (len(field.fallback), 8)
        and np.all((0 < prior) & (prior < 1))
        and np.max(np.abs(prior.sum(1) - 1)) <= 1e-11,
        "Expected eight positive rates",
    )
    order = np.argsort(-field.weights, axis=1, kind="stable")
    p = np.take_along_axis(prior, order, axis=1)
    w = np.take_along_axis(field.weights, order, axis=1)
    rem = np.cumsum(p[:, ::-1], axis=1)[:, ::-1]
    return order, p, w, rem


def path(prior, field, prob, key):
    order, p, w, r = prepare(prior, field)
    values = np.take_along_axis(prob, order, axis=1)
    future = np.empty((len(p), 7))
    for k in range(1, 8):
        future[:, k - 1] = mix(p[:, :k], values[:, :k], r[:, k], key)
    return order, p, w, r, future


def replay(prior, field, prob, key, prices):
    """All compulsory paths, with no opening decision. For design or verification only."""
    order, p, w, r, future = path(prior, field, prob, key)
    masks = np.bitwise_or.accumulate(POWERS[order], axis=1).astype(np.uint8)
    strength = np.minimum.accumulate(w[:, 1:] * future / r[:, 1:], axis=1)
    counts = np.sum(strength[None, :, :] > np.asarray(prices)[:, None, None], axis=2)
    return w[:, 0] - field.fallback, masks[np.arange(len(order)), counts]


@dataclass(frozen=True)
class Decision:
    mask: np.ndarray
    trace: np.ndarray
    billed: np.ndarray


def live(prior, field, rule, opening, continuation, call, posterior):
    """The ordinary service takes only observed probabilities, recomputing the current prefix."""
    require(
        rule in RULES
        and np.isfinite(continuation)
        and continuation >= 0
        and (opening is None or (np.isfinite(opening) and opening >= 0)),
        "Invalid charge",
    )
    order, p, w, r = prepare(prior, field)
    n = len(p)
    mask = np.zeros(n, np.uint8)
    trace = np.zeros(n, np.uint32)
    billed = np.zeros(n)
    paid = np.full((n, 7), np.nan)
    active = np.arange(n) if opening is None else np.flatnonzero(w[:, 0] - field.fallback > opening)
    for k in range(8):
        if not len(active):
            break
        j = order[active, k]
        require(not np.any(mask[active] & POWERS[j]), "Repeated location")
        mask[active] |= POWERS[j].astype(np.uint8)
        trace[active] |= (j.astype(np.uint32) + 1) << (4 * k)
        reply = call(active, j)
        require(
            reply.shape == (len(active), 7) and np.all(reply[:, 6] > 0), "Uncharged acquisition"
        )
        billed[active] += reply[:, 6]
        if k == 7:
            break
        if rule != "prior":
            paid[active, k] = posterior(active, j, reply)
        else:
            paid[active, k] = p[active, k]
        chance = mix(p[active, : k + 1], paid[active, : k + 1], r[active, k + 1], rule)
        score = w[active, k + 1] * chance / r[active, k + 1]
        active = active[score > continuation]
    receipt = verify_trace(trace, mask)
    require(
        np.array_equal(receipt, np.where(np.arange(8) < SIZE[mask, None], order, -1)),
        "Order differs from the original ranking",
    )
    return Decision(mask, trace, billed)


def bins(values, prices):
    require(
        values.ndim == 1
        and np.isfinite(values).all()
        and len(prices) > 0
        and np.min(prices) >= 0
        and np.isfinite(prices).all()
        and np.all(np.diff(prices) > 0),
        "Bad opening prices",
    )
    return np.searchsorted(prices, values, side="left")


def sums(base, compulsory, index, count):
    """Return all continuation-by-opening totals, in the order of the supplied prices."""
    n = base.shape[0]
    require(
        base.shape == index.shape == (n,)
        and compulsory.ndim == 2
        and compulsory.shape[1] == n
        and type(count) is int
        and count > 0
        and index.dtype.kind in "iu"
        and np.max(index) <= count
        and index.min() >= 0
        and np.isfinite(base).all()
        and np.isfinite(compulsory).all(),
        "Invalid price table",
    )
    carry = np.zeros((len(compulsory), count + 1))
    for j, row in enumerate(compulsory):
        carry[j] = np.bincount(index, weights=row - base, minlength=count + 1)
    return base.sum() + np.cumsum(carry[:, 1:][:, ::-1], axis=1)[:, ::-1]
