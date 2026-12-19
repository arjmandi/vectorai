"""Conditional rank probabilities, fixed observations and consistency checks."""

import numpy as np

from .native import extension
from .radius_buy import SCORES, contribute
from .recovery import norm, predict
from .rivals import BINS, direct_features, local, slate


def solve(scores, mass, active):
    result = extension("rivals").solve(scores, mass, active)
    if np.max(np.abs(result.sum((1, 2)) - 1)) > 1.0e-9 or result.min() < 0:
        raise ArithmeticError("Winner mass not conserved")
    return result


def law(last, models, centers):
    c = last.start.c
    start, w, before, new = last.history()
    joint = np.zeros((*w.shape, 16, 3))
    loc = np.zeros(joint.shape[:3])
    known = w == 4
    joint[known, 0, 1] = 1.0
    raw = c.a["prior"] + 1.5 * norm(new)
    loc[known] = raw[known, None]
    for k, index in (("cheap", w == 0), ("paid", (w > 0) & ~known)):
        i, j = np.nonzero(index)
        if not len(i):
            continue
        x = local(c, i, j, start[i, j], w[i, j], before[i, j], new[i, j])
        p = models[k].predict_proba(x, thread_count=2)
        row = np.zeros((len(i), 48))
        row[:, models[k].classes_.astype(int)] = p
        joint[i, j] = row.reshape(-1, 16, 3)
        shift = norm(new[i, j]).astype(float) if k == "paid" else np.zeros(len(i))
        loc[i, j] = c.a["prior"][i, j, None] + 1.5 * (shift[:, None] + centers[k][None, :])
    # "Earlier only" becomes impossible when the endpoints are identical.
    same = (before[:, :, :2] == new[:, :, :2]).all(2)
    joint[same, :, 1] += joint[same, :, 2]
    joint[same, :, 2] = 0
    return loc, joint


def coarsen(loc, mass, levels):
    if levels not in BINS or loc.shape[2] != 16 or mass.shape != loc.shape + (3,):
        raise ValueError("Check resolution")
    if levels == 16:
        return loc, mass
    z = loc.reshape(*loc.shape[:2], levels, -1)
    w = mass.reshape(*z.shape, 3).sum(4)
    center = z[:, :, :, 0] + np.divide(
        ((z - z[:, :, :, 0, None]) * w).sum(3),
        w.sum(3),
        out=np.zeros(z.shape[:3]),
        where=w.sum(3) > 0,
    )
    return center, mass.reshape(*z.shape, 3).sum(3)


def report(last, tensor):
    c = last.start.c
    r, h = c.r, c.first
    repeated = last.follow[r, h] > 0
    same = (last.fresh[r, h, :2] == last.start.first[:, :2]).all(1)
    latest = tensor[:, :, 1]
    p = np.where(repeated & ~same, tensor[r, h, 2], latest[r, h])
    return np.column_stack([p, latest])


def estimates(last, readers, models, centers):
    c = last.start.c
    r, h = c.r, c.first
    ok, rank, width, items, base, allowed = slate(last)
    new = last.follow > 0
    i, j = np.nonzero(new)
    v = last.start
    pts = contribute(v, readers, r, h, v.w, v.first, True)
    future = np.zeros((*new.shape, len(SCORES)))
    if len(i):
        future[i, j] = contribute(v, readers, i, j, last.follow[i, j], last.fresh[i, j])
    estimates = {
        k: np.column_stack([pts[:, idx], future[:, :, idx]]) for idx, k in enumerate(SCORES)
    }
    # Rank by the widest exposed score at each address. Suppress stale guesses.
    last_only = estimates["plain"].copy()
    last_only[new[r, h], 0] = -np.inf
    estimates["latest"] = last_only
    for use, key in ((False, "solo"), (True, "others")):
        x, i, j = direct_features(last, use)
        for label in (key, key + "_grade"):
            score = np.zeros(ok.shape)
            score[i, j] = predict(models[label], x)
            estimates[label] = score
    loc, joint = law(last, models, centers)
    every = np.ones_like(new)
    active = new.copy()
    active[r, h] = True
    for k in BINS:
        centers0, mass = coarsen(loc, joint, k)
        full = solve(centers0, mass, every)
        estimates["field" + str(k)] = report(last, full)
    estimates["eligible"] = report(last, solve(loc, joint, active))
    estimates["separate"] = report(last, full.sum(2, keepdims=True) * joint.sum(2))
    for p in (25, 50, 75):
        estimates[f"blend{p}"] = (
            p / 100 * estimates["field16"] + (1 - p / 100) * estimates["others"]
        )
    chosen = {}
    for name, value in estimates.items():
        valid = np.isfinite(value) & ok
        if name != "latest" and not np.array_equal(valid, ok):
            raise ValueError("Invalid response scores")
        for prefix, mask in (("raw_", ok), ("", allowed)):
            ranked = np.where(mask, value, -np.inf)
            choice = ranked.argmax(1)
            if not np.isfinite(ranked[c.r, choice]).all():
                # All eligible masses may be exactly zero. In that case use the first eligible item.
                raise ValueError("No eligible response")
            chosen[prefix + name] = choice
    return chosen, estimates, allowed
