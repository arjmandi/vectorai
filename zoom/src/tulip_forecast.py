"""Censor unpurchased responses in the new sensors. Maintain a distinct coarse refit."""

from dataclasses import replace

import numpy as np

from .petal import check
from .tulip_model import LEVELS, METHODS

STEPS = {k: (k, LEVELS[k]) for k in METHODS}
STEPS.update({"thin" + k: (k + "8", 1) for k in ("raw", "slope", "pulse")})


def readings(schedule):
    available = {}
    for level in range(3):
        keep = schedule.items[:, 6] <= level
        values = np.where(keep[:, None, None], schedule.values, np.nan)
        check(np.isfinite(values[keep]).all() and np.isnan(values[~keep]).all())
        block = replace(schedule, values=values).expose(level)
        for x, y in zip(block, schedule.expose(level), strict=True):
            check(x.start == y.start and x.stop == y.stop and np.array_equal(x.axis, y.axis))
            check(np.array_equal(x.logits, y.logits))
        available[level] = block
    return available


def indices(shape, top):
    valid = np.zeros(shape, bool)
    for k in top:
        x = top[k]
        check(x.shape == (shape[0], 8) and x.min() >= 0 and x.max() < shape[1])
        check((np.diff(np.sort(x, axis=1), axis=1) > 0).all())
        valid[np.arange(shape[0])[:, None], x] = True
    rows, cols = np.nonzero(valid)
    at = np.full(shape, -1, dtype="i")
    at[rows, cols] = np.arange(len(rows))
    return rows, cols, at


def validate(d, shelf):
    check(len(d) == 4 * (len(STEPS) + 2))
    for k in (*STEPS, "margin", "prior"):
        ids = d[k + "_ids"]
        z = d[k + "_location"]
        s = d[k + "_span"]
        p = d[k + "_mass"]
        check(ids.shape == z.shape == (30, 8) and np.isfinite(z).all())
        check((np.diff(np.sort(ids, axis=1), axis=1) > 0).all())
        check(s.shape == (30, 8, 32, 2) and p.shape == (30, 8, 32))
        check((p >= 0).all() and np.allclose(p.sum(2), 1))
        a, b = s[..., 0], s[..., 1]
        check((a >= 0).all() and (a < b).all() and (b <= shelf.ptr[-1]).all())
        check((shelf.ptr.searchsorted(a, "right") == shelf.ptr.searchsorted(b - 1, "right")).all())
        if "pulse" in k:
            for tag in ("ids", "location"):
                check(np.array_equal(d[k + "_" + tag], d[k.replace("pulse", "slope") + "_" + tag]))
    return d
