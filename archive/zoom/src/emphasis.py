"""Select distinctive source excerpts subject to present and future retention obligations."""

from dataclasses import dataclass

import numpy as np

from .portrait import CAPS, ensure
from .story_order import Schedule, chapter

NONE = (0, 0, 0)
HALF = (2, 2, 2)
PRIMARY = "half"


@dataclass(frozen=True)
class Plan:
    fourths: tuple[int, ...] = NONE
    bonus: bool = False
    mode: str = "field"
    repeat: float = 0.35


PLANS = {
    PRIMARY: Plan(HALF, True),
    "specialist": Plan(mode="prior"),
    "portrait": Plan(repeat=0),
    "repeat": Plan(),
    "distance": Plan(mode="sum", repeat=0),
    "distance_repeat": Plan(mode="sum"),
    "shuffled": Plan(mode="shuffled", repeat=0),
    "shuffled_repeat": Plan(mode="shuffled"),
    "average": Plan(mode="average", repeat=0),
    "average_repeat": Plan(mode="average"),
    "unlimited": Plan(repeat=1),
    "joint": Plan(NONE, True),
    "joint_sum": Plan(NONE, True, "sum"),
    "quarter": Plan((1, 1, 1), True),
    "three_quarters": Plan((3, 3, 3), True),
    "growing": Plan((1, 2, 3), True),
    "half_once": Plan(HALF, True, repeat=0),
    "half_clues": Plan(HALF),
    "half_sum": Plan(HALF, True, "sum"),
    "half_initial": Plan(HALF, True, "initial"),
    "half_specialist": Plan(HALF, True, "score"),
}
METHODS = tuple(PLANS)


def baseline(cost, rate, caps=CAPS):
    groups = chapter(cost, rate, 0, len(cost), caps)
    schedule = Schedule.prepare(groups, cost, rate)
    mask = np.zeros((len(caps), len(cost)), bool)
    for k, cap in enumerate(caps):
        mask[k, schedule.cut(cap)] = True
    return mask


def reserve(cost, lexical, candidates, need):
    """Minimum added words for a lexical quota, then most lexical tokens, retain earlier solution."""
    if need <= 0:
        return []
    size = int(cost[candidates].sum())
    ensure(size > 0 and need <= lexical[candidates].sum())
    best = np.full(size + 1, -1, dtype=int)
    best[0] = 0
    trace = np.zeros((len(candidates), size + 1), dtype=bool)
    # Copy before each update so a unit can be chosen only once.
    for k, i in enumerate(candidates):
        c = cost[i]
        prev = best[:-c].copy()
        better = (prev >= 0) & (prev + lexical[i] > best[c:])
        best[c:][better] = prev[better] + lexical[i]
        trace[k, c:] = better
    capacity = int(np.flatnonzero(best >= need)[0])
    x = capacity
    result = []
    for k in range(len(candidates) - 1, -1, -1):
        if trace[k, x]:
            i = candidates[k]
            result.append(i)
            x -= cost[i]
    ensure(x == 0 and lexical[result].sum() == best[capacity])
    return result[::-1]


def protect(cost, lexical, prior, fourths, caps=CAPS):
    ensure(cost.ndim == 1 and cost.dtype.kind in "iu" and (cost > 0).all())
    ensure(lexical.shape == cost.shape and lexical.dtype.kind in "iu" and (lexical >= 0).all())
    ensure(prior.shape == (len(caps), len(cost)) and prior.dtype == bool)
    ensure((prior[:-1] <= prior[1:]).all() and (prior @ cost <= caps).all())
    q = np.asarray(fourths)
    ensure(q.shape == (len(caps),) and q.dtype.kind in "iu" and ((q >= 0) & (q <= 4)).all())
    limit = (q * (prior @ lexical) + 3) // 4
    mandatory = np.zeros_like(prior)
    for s, want in enumerate(limit):
        if s:
            mandatory[s] = mandatory[s - 1]
        free = np.flatnonzero(prior[s] & ~mandatory[s])
        add = reserve(cost, lexical, free, int(want - mandatory[s] @ lexical))
        mandatory[s, add] = True
    ensure((mandatory <= prior).all() and (mandatory @ lexical >= limit).all())
    return mandatory


def feasible(used, core, cost, caps):
    """Each future required item already in the current selection is paid for just once."""
    room = np.asarray(caps) - (core | used) @ cost
    ensure((room >= 0).all() and (core[0] <= used).all())
    local = (~used) & (cost <= room[0])
    valid = local & (core | (cost <= room[:, None])).all(0)
    return local, valid


def potential(a, h):
    return (-np.expm1(-h) * a).mean(1)


def scale(scores, available):
    return max(1e-30, scores[available].max(initial=0.0))


def choose(d, rate, prior, core, plan, caps=CAPS):
    ensure(0 <= plan.repeat <= 1 and (core <= prior).all() and (core[:-1] <= core[1:]).all())
    ensure(len(rate) == len(d.size) and np.isfinite(rate).all() and (rate >= 0).all())
    mode = plan.mode
    if mode == "prior":
        yield from ((row.copy(), 0, 0) for row in prior)
        return
    ensure(mode in ("field", "sum", "shuffled", "average", "initial", "score"))
    pairs = d.rates(mode if mode in ("shuffled", "average") else "portrait")
    density = (4 + d.size) ** 0.75
    use = d.size <= caps[-1]
    h = d.mention @ pairs
    initial = (h.mean(1) if mode == "sum" else potential(1.0, h)) / density
    base = scale(initial, use)
    specialist = rate / scale(rate, use)
    used = np.zeros(len(rate), bool)
    overlap = np.ones(pairs.shape[1])
    weight = np.ones(len(pairs))

    def reveal(i):
        ensure(not used[i])
        used[i] = True
        a, b = d.mention.indptr[i : i + 2]
        ix = d.mention.indices[a:b]
        overlap[:] *= np.exp(-(pairs[ix] * weight[ix, None]).sum(0))
        weight[ix] *= plan.repeat

    for s, c in enumerate(caps):
        for i in np.flatnonzero(core[s] & ~used):
            reveal(i)
        blocked = 0
        attempts = 0
        while True:
            local, valid = feasible(used, core[s:], d.size, caps[s:])
            ids = np.flatnonzero(local)
            if not len(ids):
                break
            if mode == "score":
                values = specialist[ids]
            elif mode == "initial":
                values = initial[ids]
            else:
                h = d.mention[ids] @ (pairs * weight[:, None])
                gain = h.mean(1) if mode == "sum" else potential(overlap, h)
                values = gain / density[ids]
            if plan.bonus and mode != "score":
                values = values / base + specialist[ids]
            attempts += 1
            if not valid[ids[np.argmax(values)]]:
                blocked += 1
            if not valid.any():
                break
            reveal(ids[np.argmax(np.where(valid[ids], values, -np.inf))])
        ensure(used @ d.size <= c and (core[s] <= used).all())
        count = np.asarray(d.mention.T @ used.astype(float)).ravel()
        r = plan.repeat
        mass = count if r == 1 else (1 - r**count) / (1 - r)
        direct = np.exp(-(mass @ pairs))
        ensure(abs(direct - overlap).max() < 5e-13)
        yield used.copy(), blocked, attempts
