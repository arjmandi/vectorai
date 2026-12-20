"""Receive the adaptive angular observations sequentially.

Same integer ranking and likelihood table as angular_planes.acquire. The
decoder sees only previous signs and a callback into its entropy stream.
"""

import numpy as np
from qa_rate import BINARY, UNIT, apportion
from sign_interval import TOTAL
from turn_planes import GRID, MAX, table


def route(q, gain, count, profile, shift, divisor, visit):
    valid = q["valid"]
    n = len(valid)
    if (
        divisor < 0
        or shift not in (0, 384, 768)
        or not 0 <= count <= MAX * n
        or profile not in ("active", "broad")
    ):
        raise ValueError("Invalid measurement schedule")
    batch = (n + divisor - 1) // divisor if divisor else 1
    hist = q["hist"] + 1
    if profile == "broad":
        hist = np.rint(np.sqrt(hist)).astype("i8")
    mass = apportion(hist * valid, valid)
    t = np.rint(q["expected"] * GRID).astype("i4")
    cdf = table(gain)
    offsets = np.asarray((0, shift, -shift) if shift else (0,), dtype="i4")
    modes = [cdf[np.clip(t - a, -8192, 8192) + 8192] for a in offsets]
    squares = [x.astype("i4") ** 2 for x in modes]
    used = np.zeros((n, MAX), bool)
    rank = np.empty(n, "i8")
    axes = np.empty(n, "i8")
    cut = np.empty(n, "i4")

    def update(index):
        u = mass[index]
        scores = []
        for a, b in zip(modes, squares, strict=True):
            z = np.einsum("ni,nij->nj", u, a[index])
            scores.append(UNIT * np.einsum("ni,nij->nj", u, b[index]) - z * z)
        scores = np.stack(scores)
        best = np.where(used[index], -1, scores.max(0))
        choices = best.argmax(1)
        ix = np.arange(len(choices))
        rank[index] = best[ix, choices]
        axes[index] = choices
        cut[index] = offsets[scores[:, ix, choices].argmax(0)]

    update(slice(None))
    j = 0
    while j < count:
        take = min(count - j, batch, int((rank >= 0).sum()))
        if take <= 0:
            raise ValueError("No unused planes")
        i = np.argsort(-rank, kind="stable")[:take] if take > 1 else np.asarray([rank.argmax()])
        a = axes[i]
        c = cut[i]
        prop = cdf[np.clip(t[i, :, a] - c[:, None], -8192, 8192) + 8192]
        signs = visit(j, i, a, c)
        if signs is None:
            return j
        if signs.shape != i.shape or not ((signs == 0) | (signs == 1)).all():
            raise ValueError("Invalid observations")
        used[i, a] = True
        mass[i] = apportion(mass[i] * np.where(signs[:, None], prop, BINARY - prop), valid[i])
        j += take
        if j < count:
            update(i)
    return j


WEIGHT = 1 << 22
SLOPE = 48


def initialize(prob, valid):
    if (
        prob.shape != valid.shape
        or np.min(prob) < 0
        or not np.isfinite(prob).all()
        or not valid.any(1).all()
    ):
        raise ValueError("Invalid initial weights")
    x = np.rint(prob.astype("f8") * WEIGHT).astype("i8")
    if np.max(x) > WEIGHT + 64:
        raise ValueError("Not a probability")
    return np.where(valid, np.maximum(x, 1), 0)


def confidence():
    r = np.arange(-8192, 8193, dtype="f8") / GRID
    return np.clip(np.rint(TOTAL / (1.0 + np.exp(-SLOPE * r))), 1, TOTAL - 1).astype("i8")


def update(weights, prob, bit):
    # All products stay below 2**62 at the declared public alphabet size.
    likelihood = prob if bit else TOTAL - prob
    u = weights * likelihood
    total = int(u.sum())
    if total <= 0 or max(u) > np.iinfo("i8").max // WEIGHT:
        raise ValueError("Invalid conditional mass")
    return np.where(weights == 0, 0, np.maximum((u * WEIGHT + total // 2) // total, 1))


def mixture(weights, prop):
    s = int(weights.sum())
    return min(TOTAL - 1, max(1, (int(weights @ prop) + s // 2) // s))
