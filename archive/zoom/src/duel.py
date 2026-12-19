"""Exact local repair after eliminating impossible overlap maximizers."""

from math import lcm

import numpy as np

from .beacon import require
from .dice import Kernel, kernels
from .dice_trial import subset
from .native import extension


def coverage(k):
    c = np.ones((k, 1), np.int64)
    t = np.arange(1, k + 1)
    return Kernel(c, c, np.column_stack([t + 1, t + k]), "adi", ()).check()


def plans(k):
    widths = (1, 2, 3, 4, 6)
    return {"coverage": coverage(k), **kernels(k, [h for h in widths if h <= k])}


def local(w, p, candidates):
    """Candidates are in row, length, start order. Exact ties take the first."""
    require(len(candidates) > 0, "Empty set of contenders")
    count = 0
    k = w.shape[1]
    core = extension("duel")
    if k <= 30:
        q = 65536
        scores = []
        for i in range(0, len(candidates), q):
            action = candidates[i : i + q]
            C, cost = core.counts(w, p, action)
            count += cost
            scores.append(core.compact(C, action))
        y = np.concatenate(scores)
        rows = candidates[:, 0]
        order = np.lexsort((-y[:, 1], -y[:, 0], rows))
        use = order[np.r_[True, np.diff(rows[order]) > 0]]
        return candidates[use], count
    den = lcm(*range(1, 2 * k + 1))
    coef = [0] + [2 * den // t for t in range(1, 2 * k + 1)]
    winners = []
    last = -1
    for i in range(0, len(candidates), 1024):
        action = candidates[i : i + 1024]
        C, cost = core.counts(w, p, action)
        count += cost
        keep = np.flatnonzero(C.any(0))
        cols = (keep + 1).tolist()
        for row, v in zip(action, C[:, keep].tolist(), strict=True):
            group, a, m = map(int, row)
            if group != last:
                require(group > last, "Unordered contenders")
                winners.append(row)
                last = group
                best = -1
            value = sum(s * coef[j + m] for j, s in zip(cols, v, strict=True) if s)
            if value > best:
                best = value
                winners[-1] = row
    return np.array(winners), count


def available(w, p, model):
    core = extension("duel")
    require(w.shape[1] == model.k, "Kernel length")
    z = model.project(w, p)
    # Derive the extrema afresh from the maps used by this write.
    ratio = extension("dice").bounds(model.left, model.right)
    require(np.array_equal(ratio, model.ratio), "Incorrect ratio certificate")
    stats, candidates = core.screen(z, p, model.right, ratio)
    require(
        np.array_equal(np.bincount(candidates[:, 0], minlength=len(p) - 1), stats[:, 2])
        and np.all(stats[:, 2] >= 1),
        "Lost a contender",
    )
    return stats, candidates, z.nbytes


def collect(w, p, model, cheap=False):
    """Return the exact location even when all candidate overlap intervals intersect."""
    require(
        w.dtype == np.int32
        and w.ndim == 2
        and p.ndim == 1
        and p.dtype == np.int64
        and w.shape[1] == model.k,
        "Wrong mass table",
    )
    n = len(p) - 1
    out = np.full((n, 2), -1, dtype=np.int64)
    use = np.arange(n)
    if cheap:
        z = extension("duel").shortcut(w, p)
        keep = z[:, 2] == 1
        out[keep] = z[keep, :2]
        use = use[~keep]
    log = dict(
        questions=n,
        shortcut=n - len(use),
        projected=len(use),
        positions=0,
        bytes=0,
        lengths=0,
        rescan=0,
        leaders=0,
        repair=0,
        contenders=0,
        entries=0,
    )
    if len(use):
        x, q = (w, p) if n == len(use) else subset(w, p, use)
        stats, candidates, size = available(x, q, model)
        more = stats[:, 2] > 1
        single = ~more[candidates[:, 0]]
        choice = candidates[single]
        require(len(choice) == np.sum(~more), "Single candidate count")
        out[use[choice[:, 0]], 0] = choice[:, 1]
        out[use[choice[:, 0]], 1] = choice[:, 1] + choice[:, 2]
        cost = 0
        if more.any():
            final, cost = local(x, q, candidates[~single])
            require(np.array_equal(final[:, 0], np.flatnonzero(more)), "Missing repaired case")
            out[use[final[:, 0]], 0] = final[:, 1]
            out[use[final[:, 0]], 1] = final[:, 1] + final[:, 2]
        log.update(
            positions=len(x),
            bytes=size,
            lengths=int(stats[:, 0].sum()),
            rescan=int(stats[:, 1].sum()),
            leaders=int(single.sum()),
            repair=int(more.sum()),
            contenders=int((~single).sum()),
            entries=int(cost),
        )
    require(
        (out[:, 0] >= 0).all()
        and (out[:, 1] > out[:, 0]).all()
        and (out[:, 1] <= np.diff(p)).all()
        and (out[:, 1] - out[:, 0] <= model.k).all()
        and n == log["shortcut"] + log["leaders"] + log["repair"],
        "Not a complete decision",
    )
    return out, log
