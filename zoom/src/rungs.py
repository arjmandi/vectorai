"""Two purchases per request. Reveal only the second prices the serial order would see."""

from dataclasses import dataclass
from heapq import heappop, heappush

import numpy as np

BUDGETS = (400, 500, 625, 750, 875)
INDEX = ("index", "signed", "mean", "myopic", "error", "doubt")
OTHERS = ("fill", "jump", "reserve", "half", "middle")
METHODS = INDEX + OTHERS


def length(x):
    c = np.asarray(x)
    if (
        c.ndim != 1
        or not len(c)
        or not np.issubdtype(c.dtype, np.integer)
        or not (c > 0).all()
        or c.max() > (1 << 60) // len(c)
    ):
        raise ValueError("Check work per continuation")
    return c.astype(np.int64, copy=False)


def allowance(cost, per_mille):
    n = int(length(cost).sum())
    if not isinstance(per_mille, (int, np.integer)) or not 334 <= per_mille <= 1000:
        raise ValueError("Need a feasible charge")
    return (3 * int(per_mille) * n) // 1000 - n


def prices(x, n):
    h = np.asarray(x, dtype=np.float64)
    if h.shape != (n,) or not np.isfinite(h).all():
        raise ValueError("Check price")
    return h


def prepare(first, cost, cap, positive):
    c = length(cost)
    if not isinstance(cap, (int, np.integer)) or cap < 0:
        raise ValueError("Check extra allowance")
    h = prices(first, len(c))
    ids = np.argsort(-h, kind="stable")
    if positive:
        ids = ids[h[ids] > 0]
    return h, c, ids


def waves_bound(cost, paid):
    """Bound by the price of first visits, even when some requests have very long inputs."""
    c = length(cost)
    p = int(paid)
    if p < 0 or 0 < p < c.min():
        raise ValueError("Invalid payment")
    if not p:
        return 0
    return (1 if c.min() == c.max() else 2) * (p // int(c.min())).bit_length()


@dataclass(frozen=True)
class Receipt:
    stages: np.ndarray
    spent: int
    rounds: tuple
    order: tuple


def result(stage, c, cap, waves, order=()):
    if not np.all((0 <= stage) & (stage <= 2)) or sum(waves) != int((stage > 0).sum()):
        raise ArithmeticError("Incorrect visit record")
    paid = int(stage @ c)
    if paid > cap:
        raise ArithmeticError("Overspent")
    return Receipt(stage, paid, tuple(waves), tuple(order))


def serial(first, cost, cap, reveal, *, positive=True, skip=False):
    """Compare actual bids at every decision. No candidate can be revisited before it enters."""
    h, c, ids = prepare(first, cost, cap, positive)
    heap = [(-float(h[j]), k, 0) for k, j in enumerate(ids)]
    out = np.zeros(len(c), np.int8)
    steps = []
    left = int(cap)
    visits = 0
    while heap:
        value, k, stage = heappop(heap)
        j = int(ids[k])
        if left < c[j]:
            if skip:
                continue
            break
        left -= int(c[j])
        out[j] += 1
        steps.append((j, stage))
        if stage == 0:
            visits += 1
            (b,) = prices(reveal(np.array([j])), 1)
            if not positive or b > 0:
                heappush(heap, (-float(b), k, 1))
    return result(out, c, cap, [1] * visits, steps)


def prefix(h, c, ids, k, bids, cap):
    """Upper bound preceding charges by duplicating each unknown earlier price."""
    pending = ids[k:]
    cost = c[pending]
    # The next first purchase is charged once. Earlier pending purchases can cost twice.
    worst = c[ids[:k]].sum() + 2 * cost.cumsum() - cost
    if k:
        # Every admitted parent has an earlier rank, and therefore wins price ties.
        seq = np.argsort(-bids, kind="stable")
        count = np.searchsorted(-bids[seq], -h[pending], side="right")
        worst += np.r_[0, np.cumsum(c[ids[:k][seq]])][count]
    return k + int(np.searchsorted(worst, cap, side="right"))


def parallel(first, cost, cap, reveal, *, positive=True):
    """One vectorized callback per wave. The final block can run once for all selected cases."""
    h, c, ids = prepare(first, cost, cap, positive)
    b = np.empty(len(ids))
    k = 0
    waves = []
    while k < len(ids):
        end = prefix(h, c, ids, k, b[:k], cap)
        if end == k:
            break
        b[k:end] = prices(reveal(ids[k:end].copy()), end - k)
        waves.append(end - k)
        k = end
    accepted = ids[:k]
    if len(waves) > waves_bound(c, c[accepted].sum()):
        raise ArithmeticError("Too many purchase waves")
    # Release second visits in decreasing covered price, immediately after the parent at a tie.
    best = h[accepted]
    pair = np.column_stack((best, np.minimum(best, b[:k]))).reshape(-1)
    sorted_ids = np.argsort(-pair, kind="stable")
    if positive:
        sorted_ids = sorted_ids[pair[sorted_ids] > 0]
    if k < len(ids):
        # A known, unaffordable first visit blocks lower later bids as well.
        sorted_ids = sorted_ids[pair[sorted_ids] >= h[ids[k]]]
    chosen = sorted_ids[np.cumsum(c[accepted[sorted_ids // 2]]) <= cap]
    out = np.zeros(len(c), np.int8)
    np.add.at(out, accepted[chosen // 2], 1)
    if not np.array_equal(np.sort(chosen[chosen % 2 == 0] // 2), np.arange(k)):
        raise ArithmeticError("Bought a hidden bid that the serial reader would skip")
    steps = zip(accepted[chosen // 2].tolist(), (chosen % 2).tolist(), strict=True)
    return result(out, c, cap, waves, steps)


def covered(first, second, cost, cap):
    """Diagnostic fractional upper value for a full realization, independent of the allocator."""
    h, c, _ = prepare(first, cost, cap, False)
    b = prices(second, len(c))
    v = np.maximum(0, np.r_[h, np.minimum(h, b)])
    order = np.argsort(-v, kind="stable")
    weights = np.tile(c, 2)[order]
    votes = np.clip(int(cap) - weights.cumsum() + weights, 0, weights)
    return float(votes @ v[order])


def realized(first, second, cost, stage):
    """The adjusted sample payoff whose expectation equals the expected gain under true beliefs."""
    c = length(cost)
    h, b = [prices(x, len(c)) for x in (first, second)]
    x = np.asarray(stage)
    if x.shape != c.shape or not np.isin(x, (0, 1, 2)).all():
        raise ValueError("Invalid realized purchases")
    return float(c @ ((x >= 1) * (h - np.maximum(0, b - h)) + (x >= 2) * b))


def any_bids(value, costs, budget):
    v = prices(value, len(costs))
    out = []
    for i in np.argsort(-v, kind="stable"):
        if v[i] <= 0:
            break
        if costs[i] <= budget:
            out.append(i)
            budget -= int(costs[i])
    return np.asarray(out, dtype=int)


def blocks(first, cost, cap, reveal, method, *, prior=None):
    """Alternative two-round orders. Use only a forecast for the second purchase until paid."""
    h, c, ids = prepare(first, cost, cap, True)
    out = np.zeros(len(c), np.int8)
    if method == "jump":
        chosen = any_bids(h, 2 * c, cap)
        out[chosen] = 2
        return result(out, c, cap, [len(chosen)] if len(chosen) else [])
    if method == "half":
        chosen = any_bids(h, c, cap // 2)
    elif method == "middle":
        chosen = any_bids(h, c, cap)
    elif method == "reserve":
        from .absence_cap import price_for

        possible, prob = prior
        price = price_for(h, possible, prob, c, cap)
        chosen = ids[h[ids] > price]
    else:
        raise ValueError("Invalid alternative")
    if len(chosen):
        out[chosen] = 1
        b = prices(reveal(chosen.copy()), len(chosen))
        final = any_bids(b, c[chosen], int(cap - c[chosen].sum()))
        out[chosen[final]] = 2
    return result(out, c, cap, [len(chosen)] if len(chosen) else [])
