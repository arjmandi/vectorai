"""Features visible when deciding how much of a challenger to read."""

import numpy as np

from .recovery import WIDTHS, Context, norm, predict, stack

FACTOR = {"admit": "need", "flow": "path", "credit": "source"}
DIRECT = ("joint", "path_joint", "gain", "naive")
FINAL = ("deliver", "copy")
ALL = (*FACTOR, *DIRECT, *FINAL)


def overlap(left, r, a, b):
    area = np.maximum(0, np.minimum(r, b) - np.maximum(left, a))
    return area / np.maximum(1, np.maximum(r - left, b - a))


class Offer:
    """One common pre-purchase information set with an independent menu per address."""

    def __init__(self, c: Context, w, first):
        if not np.array_equal(c.literal(w), w):
            raise ValueError("Noncanonical first action")
        if (
            first.shape != (c.n, 5)
            or not np.isfinite(first).all()
            or (first[:, 0] >= first[:, 1]).any()
        ):
            raise ValueError("Invalid opening reply")
        self.c = c
        self.w = w
        self.first = first
        self.data = c.inputs(w, first)
        self.widths = levels = np.arange(1, 5, dtype="i")
        size = np.asarray(WIDTHS)
        eligible = (c.a["lengths"][:, :, None] > size) | (levels == 4)
        eligible[c.r, c.first] &= levels > w[:, None]
        self.valid = eligible
        self.first_fee = c.front[c.r, w]

    def basis(self, i, j, width):
        c = self.c
        gap = c.full[i, j]
        fee = np.where(width > 0, c.costs[i, j, width - 1], 0)
        size = c.a["lengths"][i, j]
        words = np.maximum(0, fee - c.a["question"][i] - 3)
        return stack(
            [
                self.data[i * c.m + j],
                width,
                fee,
                fee / gap,
                words,
                words / size,
                (words < size) & (width > 0),
                width == 4,
                gap - fee,
                j == c.first[i],
                width - self.w[i],
                fee - self.first_fee[i],
            ]
        )

    def terminal(self, i, j, width, replies, opening):
        c = self.c
        y = replies
        if y.shape != (len(i), 5) or not np.isfinite(y).all() or (y[:, 0] >= y[:, 1]).any():
            raise ValueError("Missing or invalid response")
        lo, hi = y[:, :2].T
        a, b = c.a["starts"][i, j], c.a["ends"][i, j]
        f, g = self.first[i, :2].T
        peak = norm(y)
        return stack(
            [
                self.basis(i, j, width),
                y,
                hi - lo,
                peak,
                width == 0,
                np.full(len(i), opening),
                lo == a,
                hi == b,
                overlap(lo, hi, a, b),
                (lo == f) & (j == c.first[i]),
                (hi == g) & (j == c.first[i]),
                overlap(lo, hi, f, g) * (j == c.first[i]),
                peak - norm(self.first)[i],
                peak * 1.5 + c.a["prior"][i, j],
            ]
        )

    def forecast(self, task, models):
        if task not in (*FACTOR, *DIRECT):
            raise ValueError("Invalid challenger forecast")
        c = self.c
        out = np.zeros(self.valid.shape)
        if task in FACTOR:
            key = FACTOR[task]
            odds = predict(models[key], self.data).reshape(c.full.shape)
            ok = self.valid.copy()
            if key != "source":
                ok[:, :, 3] = False
                out[:, :, 3] = self.valid[:, :, 3] * odds
            i, j, w = np.nonzero(ok)
            if len(i):
                out[i, j, w] = odds[i, j] * predict(models[task], self.basis(i, j, w + 1))
        else:
            i, j, w = np.nonzero(self.valid)
            if len(i):
                out[i, j, w] = predict(models[task], self.basis(i, j, w + 1))
        if not np.isfinite(out).all() or out.min() < 0 or out.max() > 1 + 1e-8:
            raise ValueError("Invalid bid")
        return out
