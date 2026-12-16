"""Temperature field of legal quotations and its response to a change in resolution."""

from dataclasses import dataclass

import numpy as np

from .beacon import locate, require
from .native import extension

TIMES = (0.5, 1.0, 2.0)
STATS = ("log_Z", "energy", "variance", "entropy", "length")
REWARDS = ("exact", "any", "dice", "square", "left", "right", "covers", "inside")
FIELDS = (*STATS, *REWARDS, *("rate_" + k for k in REWARDS))
INDEPENDENT = ("log_Z", "entropy", "peak", "choice", "left", "inside", "right", "distance")
VIEWS = ("heads", "unit", "times", "rates", "local", "flow", "joined")
BASE = ("word", "repair")
LIMIT = 30


@dataclass(frozen=True)
class Field:
    pair: np.ndarray
    side: np.ndarray

    def feature(self, view):
        require(view in VIEWS[:4] and self.pair.shape[1] == len(TIMES), "Unknown field")
        n = len(self.pair)
        if view == "heads":
            return self.side
        values = self.pair[:, :, : -len(REWARDS)] if view != "rates" else self.pair
        if view == "unit":
            values = values[:, TIMES.index(1.0)]
        return values.reshape(n, -1)


def solve(x, ptr, spans, times=TIMES, cap=LIMIT, compact=True):
    """For each leading quotation one interval of the original start, end and middle logits."""
    ptr = np.asarray(ptr)
    spans = np.asarray(spans)
    require(
        ptr.dtype.kind in "iu"
        and spans.dtype.kind in "iu"
        and type(cap) is int
        and type(compact) is bool,
        "Expected integer offsets",
    )
    pair, side = extension("halo").features(x, ptr, spans, np.asarray(times), cap, compact)
    require(
        pair.shape == (len(ptr) - 1, len(times), len(FIELDS))
        and side.shape == (len(ptr) - 1, 3 * len(INDEPENDENT))
        and np.isfinite(pair).all()
        and np.isfinite(side).all(),
        "Invalid moments",
    )
    return Field(pair, side)


def enumerate_pairs(x, a, b, t, cap):
    """Literal pairs for numerical checks. Separate from the rolling block method."""
    n = len(x)
    i = np.repeat(np.arange(n), cap)
    j = i + np.tile(np.arange(1, cap + 1), n)
    keep = j <= n
    i, j = i[keep], j[keep]
    g = x[i, 0].astype(float) + x[j - 1, 1].astype(float)
    val = t * g
    w = np.exp(val - val.max())
    z = np.log(w.sum()) + val.max()
    w /= w.sum()
    mean = w @ g
    delta = g - mean
    common = np.maximum(0, np.minimum(b, j) - np.maximum(a, i))
    dice = 2 * common / (b - a + j - i)
    marks = np.column_stack(
        (
            (i == a) & (j == b),
            common > 0,
            dice,
            dice**2,
            i == a,
            j == b,
            (i <= a) & (j >= b),
            (i >= a) & (j <= b),
        )
    )
    return np.r_[z, mean, w @ (delta**2), z - t * mean, w @ (j - i), w @ marks, (w * delta) @ marks]


def extra_pointer(y, extra):
    """Independent pointer at the *same* location, and its own leading score and choices."""
    i, j = np.arange(len(extra)), locate(y)
    require(
        extra.shape == y["head"].shape
        and np.isfinite(extra).all()
        and (extra[:, :, :2] == np.floor(extra[:, :, :2])).all()
        and (extra[:, :, 0] >= 0).all()
        and (extra[:, :, 0] < extra[:, :, 1]).all()
        and (extra[:, :, 1] <= y["lengths"]).all(),
        "Invalid second proposal",
    )
    focus = locate(dict(y, head=extra))
    u, v = y["head"][i, j], extra[i, j]
    a, b = u[:, :2].T
    c, d = v[:, :2].T
    overlap = np.maximum(0, np.minimum(b, d) - np.maximum(a, c))
    return np.column_stack(
        (
            v,
            v - u,
            extra[i, focus],
            focus == j,
            a == c,
            b == d,
            (a == c) & (b == d),
            overlap / (b - a),
            overlap / (d - c),
            2 * overlap / (b - a + d - c),
            d - c,
            extra[:, :, 2:].reshape(len(i), -1),
        )
    )


def combine(y, field, local, flow):
    out = {k: field.feature(k) for k in VIEWS[:4]}
    out["local"] = extra_pointer(y, local)
    out["flow"] = extra_pointer(y, flow)
    out["joined"] = np.column_stack((out["rates"], out["flow"]))
    return {k: x.astype("f") for k, x in out.items()}
