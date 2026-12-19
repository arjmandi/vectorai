"""Reveal individual signals only while they can affect a robust sequence of views."""

from dataclasses import dataclass

import numpy as np

from .viewplan import certificate, decide, mass, regret, tolerance


def bounds(anchor, low, high, cap):
    """Clip the response to a fixed radius around the inexpensive model."""
    anchor, low, high = (np.asarray(x, "d") for x in (anchor, low, high))
    if (
        anchor.ndim != 2
        or low.shape != anchor.shape
        or high.shape != anchor.shape
        or np.any(low > high + 1e-10)
    ):
        raise ValueError("Check logit bound shapes and order")
    if not (
        cap >= 0
        and np.isfinite(anchor).all()
        and np.isfinite(low).all()
        and np.isfinite(high).all()
    ):
        raise ValueError("Check logit ranges")
    a, b = anchor - cap, anchor + cap
    left, right = mass(np.clip(low, a, b)), mass(np.clip(high, a, b))
    return left, right, np.clip(mass(anchor), left, right)


def reveal_order(lo, hi, prior, cuts, kind="swing"):
    """Cheap score order, upper bound, interval width or size of possible substitutions."""
    if kind == "priority":
        score = prior
    elif kind == "upper":
        score = hi
    elif kind == "width":
        score = hi - lo
    elif kind == "swing":
        rank = np.argsort(np.argsort(-prior, axis=1, kind="stable"), axis=1)
        score = np.zeros_like(hi)
        for k in cuts:
            if k == lo.shape[1]:
                continue
            inside = rank < k
            best_out = np.max(np.where(inside, 0, hi), axis=1, keepdims=True)
            worst_in = np.min(np.where(inside, lo, hi.max() + 1), axis=1, keepdims=True)
            effect = np.where(inside, best_out - lo, hi - worst_in)
            score += np.minimum(hi - lo, np.maximum(0, effect))
    else:
        raise ValueError(kind)
    return np.lexsort((-hi, -score, lo == hi), axis=1)


def challenger(lo, hi, prior, cuts, r):
    """Test the item offering the largest reduction of exposed, positive substitutions."""
    rank = np.argsort(np.argsort(-prior, axis=1, kind="stable"), axis=1)
    adjustment = lo + (1 - r) * (hi - lo)
    idx = np.arange(len(lo))[:, None]
    target = np.zeros_like(adjustment)
    for k in cuts:
        width = min(k, lo.shape[1] - k)
        if not width:
            continue
        inside = rank < k
        better = np.argsort(np.where(inside, np.inf, -adjustment), axis=1)[:, :width]
        worse = np.argsort(np.where(inside, lo, np.inf), axis=1)[:, :width]
        gap = np.maximum(0.0, adjustment[idx, better] - lo[idx, worse])
        active = gap.sum(1, keepdims=True) > r * lo.sum(1, keepdims=True)
        for choice in (better, worse):
            target[idx, choice] += np.minimum(gap * active, hi[idx, choice] - lo[idx, choice])
    return np.lexsort((-hi, -target, lo == hi), axis=1)[:, 0]


@dataclass(frozen=True)
class Checked:
    order: np.ndarray
    paid: np.ndarray
    attempts: np.ndarray
    fallback: np.ndarray
    visits: np.ndarray
    prunes: np.ndarray
    predicted_loss: np.ndarray


def check(lo, hi, prior, cuts, r, read, kind="swing", direct=False, states=10000):
    """The callable read(rows, addresses) is the only channel to the costly predictions."""
    lo, hi, prior = (np.asarray(a).copy() for a in (lo, hi, prior))
    if (
        lo.ndim != 2
        or hi.shape != lo.shape
        or prior.shape != lo.shape
        or np.any(lo > prior)
        or np.any(prior > hi)
    ):
        raise ValueError("Prior must lie within matching bounds")
    n, m = lo.shape
    cuts = tuple(cuts)
    if not n or not cuts or not 1 <= min(cuts) <= max(cuts) <= m:
        raise ValueError("Check dimensions and cuts")
    plan = None if kind in ("dynamic", "challenge") else reveal_order(lo, hi, prior, cuts, kind)
    r = tolerance(r)
    paid = np.zeros_like(lo, bool)
    order = np.full((n, m), -1, "i")
    pending = np.arange(n)
    attempts, unresolved, visits, prunes = np.zeros((4, n), "i8")
    for step in range(m + 1):
        decision = decide(lo[pending], hi[pending], prior[pending], cuts, r, states, direct)
        finished = decision.status == 1
        visits[pending] += decision.visited
        prunes[pending] += decision.pruned
        attempts[pending] += 1
        if not direct:
            unresolved[pending] += decision.status == -1
        order[pending[finished]] = decision.order[finished]
        if finished.all():
            break
        pending = pending[~finished]
        if step == m:
            raise RuntimeError("Fully exposed records must be feasible")
        if kind == "dynamic":
            chosen = reveal_order(lo[pending], hi[pending], prior[pending], cuts, "swing")[:, 0]
        elif kind == "challenge":
            chosen = challenger(lo[pending], hi[pending], prior[pending], cuts, r)
        else:
            chosen = plan[pending, step]
        idx = (pending, chosen)
        assert (lo[idx] < hi[idx]).all() and not paid[idx].any()
        signal = np.asarray(read(*idx))
        if (
            signal.shape != pending.shape
            or not np.all((signal >= lo[idx]) & (signal <= hi[idx]))
            or not np.array_equal(np.rint(signal), signal)
        ):
            raise ValueError("Observed value outside its declared interval")
        paid[idx] = True
        lo[idx] = hi[idx] = prior[idx] = signal
    slacks = certificate(lo, hi, order, cuts, r)
    if np.any(slacks < 0):
        raise RuntimeError("Invalid nested list")
    return Checked(
        order, paid, attempts, unresolved, visits, prunes, regret(prior, order, cuts).max(1)
    )


def simulate(d, cuts, cap, r, kind="swing", direct=False, states=10000):
    """Replay wrapper with the full table reserved for indexed reads and independent audit."""
    anchor, low, high, truth = d
    lo, hi, prior = bounds(anchor, low, high, cap)

    def read(rows, idx):
        a, b = anchor[rows, idx], truth[rows, idx]
        return mass(np.clip(b, a - cap, a + cap))

    result = check(lo, hi, prior, cuts, r, read, kind, direct, states)
    observed = mass(np.clip(truth, anchor - cap, anchor + cap))
    if not np.all((lo <= observed) & (observed <= hi)):
        raise ValueError("Invalid response bounds")
    loss = regret(observed, result.order, cuts).max(1)
    if np.any(loss > r):
        raise RuntimeError("Loss exceeded guarantee")
    return result, loss
