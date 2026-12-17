"""Range addition over every threshold schedule. Arrival itself is an observation."""

from itertools import product

import numpy as np

from .glimpse_policy import LAST, STEPS
from .portrait import ensure

GATES = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, np.inf)
MODES = ("repair", "shared", "free")
EARLY = tuple(range(LAST))


def choices(gates=GATES):
    return np.array(list(product(np.arange(len(gates)), repeat=LAST)), dtype=np.int32)


def shared(schedules, gates=GATES):
    silent = len(gates) - 1
    return np.logical_or.reduce(
        [
            (schedules[:, :k] == silent).all(1)
            & (schedules[:, k:] == schedules[:, k : k + 1]).all(1)
            for k in EARLY
        ]
    )


def rule(stops):
    return np.array(
        [np.inf if j < stops["first"] or stops["gap"] < 0 else stops["gap"] for j in EARLY]
    )


def encode(v):
    return [float(x) if np.isfinite(x) else -1.0 for x in v]


def decode(v):
    x = np.array(v, float)
    ensure(x.shape == (LAST,) and np.isfinite(x).all())
    return np.where(x < 0.0, np.inf, x)


def route(data, limits):
    """Return observation stage, actual classifier and nonterminal confidence checks."""
    ensure(limits.shape == (LAST,) and np.all(limits >= 0.0))
    live = data["terminal"][:, :LAST] == 0
    hit = live & (data["gap"][:, :LAST] >= limits)
    keep = np.where(hit, np.arange(LAST), LAST).min(1)
    q = np.arange(len(keep))
    end = np.minimum(keep, data["terminal"].argmax(1))
    checks = (live & np.isfinite(limits) & (np.arange(LAST) <= end[:, None])).sum(1)
    ensure(np.array_equal(data["words"][q, end], data["words"][q, keep]))
    return end, keep, checks


def prices(panel, data, limits):
    end, stage, checks = route(data, limits)
    q = np.arange(panel.q)
    bill = int(data["words"][q, end].sum())
    delta = panel.weights @ (data["top"][q, stage] - data["top"][:, LAST])
    return np.r_[delta, bill, checks.sum()]


def field(panel, data, gates=GATES):
    """All schedules in one sweep. The first B columns are changes per book."""
    g = np.asarray(gates, float)
    b = len(g)
    ensure(b >= 2 and (np.diff(g) > 0).all() and g[-1] == np.inf and g[0] >= 0)
    width = panel.books
    owner = panel.weights.argmax(0)
    row = np.arange(panel.q)
    weights = panel.weights[owner, row]
    ensure(np.count_nonzero(panel.weights) == panel.q and (weights > 0).all())
    r = np.searchsorted(g, data["gap"][:, :LAST], side="right")
    shape = (b + 1,) * LAST
    alpha = (b + 1) ** np.arange(LAST - 1, -1, -1)
    corners = np.array(list(product((0, 1), repeat=LAST)))
    sign = 1.0 - 2.0 * (corners.sum(1) % 2)
    diff = np.zeros((np.prod(shape), width + 2), float)
    for k in EARLY:
        idx = row[data["terminal"][:, k] == 0]
        if len(idx) == 0:
            continue
        lo = np.zeros((len(idx), LAST), int)
        hi = np.full_like(lo, b)
        lo[:, :k] = r[idx, :k]
        hi[:, k] = r[idx, k]
        offsets = ((hi - lo) * alpha) @ corners.T + (lo @ alpha)[:, None]
        # Only one quality channel receives this request, the title it belongs to.
        quality = (data["top"][idx, k] - data["top"][idx, -1]) * weights[idx]
        cost = data["words"][idx, k] - data["words"][idx, -1]
        np.add.at(diff, (offsets, owner[idx, None]), quality[:, None] * sign)
        np.add.at(diff[:, width], offsets, cost[:, None] * sign)
        hi[:, k] = b - 1
        check = ((hi - lo) * alpha) @ corners.T + (lo @ alpha)[:, None]
        np.add.at(diff[:, width + 1], check, np.broadcast_to(sign, check.shape))
    diff = diff.reshape((*shape, width + 2))
    for k in EARLY:
        np.cumsum(diff, axis=k, out=diff)
    out = diff[(slice(None, -1),) * LAST].reshape(-1, width + 2).copy()
    out[:, width] += int(data["words"][:, -1].sum())
    ensure(np.all(out[:, width:] >= 0) and np.array_equal(np.rint(out[:, width:]), out[:, width:]))
    return out


def optimize(panel, data, gates=GATES):
    schedules = choices(gates)
    fixed = shared(schedules, gates)
    grid = field(panel, data, gates)
    deltas, words, checks = grid[:, :-2], grid[:, -2], grid[:, -1]
    effect = deltas.mean(1)
    conservative = effect - 1.96 * deltas.std(1, ddof=1) / np.sqrt(panel.books)
    ok = (effect >= -0.0025 - 1e-12) & (conservative >= -0.01 - 1e-12)
    total = data["words"][:, -1].sum()
    under = words <= total * 0.40
    out = []
    for mode, candidates in (("shared", fixed), ("free", np.ones(len(schedules), bool))):
        good = ok & candidates
        use = good & under
        if not use.any():
            use = good
        ids = np.flatnonzero(use)
        ensure(len(ids))
        order = np.lexsort(
            (ids, checks[ids], -effect[ids].round(12), -conservative[ids].round(12), words[ids])
        )
        k = ids[order[0]]
        values = np.array(gates)[schedules[k]]
        ensure(np.max(abs(grid[k] - prices(panel, data, values))) < 1e-10)
        out.append(
            dict(
                mode=mode,
                gates=encode(values),
                schedules=int(candidates.sum()),
                eligible=int(good.sum()),
                under=int((good & under).sum()),
                row=int(k),
                effect=effect[k],
                normal=conservative[k],
                words=int(words[k]),
                fraction=words[k] / total,
                checks=int(checks[k]),
            )
        )
    return out


def upper(costs, scores, cap):
    """Envelope at one price per draw, after picking the best model at each length."""
    ensure(costs.shape == scores.shape == (len(cap), STEPS))
    c = costs.astype(float)
    ans = np.full(len(cap), -np.inf)
    for i in range(STEPS):
        valid = c[:, i] <= cap
        ans[valid] = np.maximum(ans[valid], scores[valid, i])
        for j in range(i + 1, STEPS):
            live = valid & (c[:, j] > cap)
            r = (cap[live] - c[live, i]) / (c[live, j] - c[live, i])
            ans[live] = np.maximum(ans[live], (1.0 - r) * scores[live, i] + r * scores[live, j])
    ensure(np.isfinite(ans).all())
    return ans
