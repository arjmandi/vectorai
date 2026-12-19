"""An address estimate that cannot see the previous locator's proposal."""

import numpy as np
from scipy.special import expit, logit

from .beacon import require
from .gather import BASE, pick

VIEWS = ("single", "field")
TARGETS = ("source", "paid")
WORDS = tuple(k for k in range(16) if k not in (4, 11, 12))


def sites(y, bag, matches, view):
    n = len(y["question"])
    require(
        view in VIEWS and matches.shape[:2] == (n, 8) and bag.shape == (n, 8, 16),
        "Wrong address views",
    )
    # The final number per scale depends on the interval produced by the locator.
    a = pick(matches, view)
    take = [j for j in range(a.shape[-1]) if j < BASE or (j - BASE) % 7 != 6]
    z = np.concatenate(
        (y["prior"][:, :, None], y["lengths"][:, :, None], bag[:, :, WORDS], a[:, :, take]), axis=2
    ).astype(float)
    require(np.isfinite(z).all(), "Missing content")
    local = np.concatenate((z, z - z.max(1, keepdims=True), z - z.mean(1, keepdims=True)), axis=2)
    result = np.column_stack(
        (
            local.reshape(n * 8, -1),
            np.repeat(y["question"], 8),
            np.repeat(y["lead"], 8),
            np.tile(np.arange(8), n),
        )
    )
    return np.ascontiguousarray(result, dtype=np.float32)


def responses(x, i, j, paid):
    t = np.asarray(paid, float)
    require(
        i.ndim == 1
        and i.shape == j.shape == (len(t),)
        and t.shape[1:] == (7,)
        and len(x) % 8 == 0
        and i.dtype.kind in "iu"
        and j.dtype.kind in "iu"
        and np.all((0 <= i) & (i < len(x) // 8))
        and np.all((0 <= j) & (j < 8))
        and np.isfinite(t).all()
        and (t[:, 0] < t[:, 1]).all()
        and (t[:, 6] > 0).all(),
        "Invalid purchase",
    )
    v = x[i * 8 + j]
    r = t[:, 2] - 0.5 * t[:, 3]
    return np.ascontiguousarray(
        np.column_stack((v, t, r, v[:, 0] + 1.5 * r, t[:, 1] - t[:, 0])), dtype=np.float32
    )


def flow(weak, rich, time):
    r = np.asarray(rich, dtype=float)
    w = np.asarray(weak, dtype=float)
    require(
        w.shape == r.shape and 0 <= time <= 1 and ((r > 0) & (r < 1) & (w > 0) & (w < 1)).all(),
        "Forecast outside its domain",
    )
    if time == 0:
        return w.copy()
    if time == 1:
        return r.copy()
    return expit((1 - time) * logit(w) + time * logit(r))


class Mixed:
    def __init__(self, rich, weak, before, after):
        require(rich.y is weak.y and rich.n == weak.n and 0 <= after <= 1, "Mismatched beliefs")
        self.y = rich.y
        self.n = rich.n
        self.leader = rich.leader
        self.weak = weak
        self.rich = rich
        self.time = after
        self.values = dict(
            shortfall=rich.values["shortfall"],
            source=flow(weak.source, rich.values["source"], before),
        )

    def after(self, i, j, packet):
        if self.time == 0:
            return self.weak.after(i, j, packet)
        if self.time == 1:
            return self.rich.after(i, j, packet)
        return flow(self.weak.after(i, j, packet), self.rich.after(i, j, packet), self.time)
