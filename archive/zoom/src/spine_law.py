"""Reference double-precision flow for skipped query states and declared arithmetic."""

from dataclasses import dataclass

import numpy as np


def terms(z, s, gap, method, ridge, floor=1e-6):
    if (
        z.ndim != 3
        or not 1 <= gap <= s < z.shape[0]
        or min(z.shape) <= 0
        or not np.isfinite(z).all()
        or not np.isfinite((ridge, floor)).all()
        or min(ridge, floor) <= 0
        or method not in ("state", "two", "slope")
    ):
        raise ValueError("Check depths, normalized states and penalties")
    x = z[s]
    other = z[s - gap]
    if method == "state":
        other = np.zeros_like(x)
    elif method == "slope":
        other = (x - other) / gap
    z0 = np.stack([x, other], 2)
    mean = z0.mean(axis=0)
    design = z0 - mean
    penalty = ridge * np.maximum((design**2).mean(axis=0), floor)
    return design, mean, penalty


def ridge_ls(design, penalty, change):
    """Tall centered least squares for one coordinate, multiple depths."""
    m = len(design)
    x = np.vstack([design, np.diag(np.sqrt(m * penalty))])
    y = change - change.mean(axis=0)
    return np.linalg.lstsq(x, np.vstack([y, np.zeros((2, change.shape[1]))]), rcond=None)[0]


def fit(z, stop, gap=4, method="slope", ridge=0.1, through_steps=True):
    z = np.asarray(z, dtype=float)
    x, mean, penalty = terms(z, stop, gap, method, ridge)
    values = z[stop:]
    change = np.diff(values, axis=0, prepend=values[:1]) if through_steps else values - values[0]
    coef = []
    for i in range(z.shape[2]):
        uv = ridge_ls(x[:, i], penalty[i], change[:, :, i].T)
        offset = change[:, :, i].mean(1) - mean[i] @ uv
        coef.append(np.vstack([uv, offset]).T)
    c = np.stack(coef, axis=2)
    return np.cumsum(c, axis=0) if through_steps else c


def tri(i):
    return i * (i + 1) // 2


@dataclass(frozen=True)
class Arithmetic:
    layers: int = 36
    hidden: int = 2560
    inner: int = 9728
    q: int = 32
    kv: int = 8
    head: int = 128
    vocab: int = 151936

    @property
    def dense(self):
        return 2 * self.hidden * (self.q + self.kv) * self.head + 3 * self.inner * self.hidden

    @property
    def pair(self):
        return 2 * self.q * self.head

    @property
    def write(self):
        return 2 * self.hidden * self.kv * self.head

    def charge(self, length, kept, stop, tail=1, mode="copy"):
        if (
            min(length, kept, stop, tail) < 1
            or stop > self.layers
            or mode not in ("early", "two_first", "omit", "copy", "slope", "state", "two")
        ):
            raise ValueError("Invalid attention bill")
        a = min(length, tail)
        b = length - a
        start = stop * (length * self.dense + self.pair * (length * kept + tri(length)))
        if mode == "early":
            per = 0
        elif mode == "two_first":
            per = self.dense + 2 * self.pair
        else:
            per = a * self.dense + self.pair * (a * kept + tri(a))
            if mode != "omit":
                per += b * (self.write + a * self.pair)
        return start + (self.layers - stop) * per + self.hidden * self.vocab
