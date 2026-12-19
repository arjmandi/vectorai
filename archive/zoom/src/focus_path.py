"""Nested source intervals inside a reader. Positions refer to tokens in the original window."""

from dataclasses import dataclass

import numpy as np

from .native import extension


@dataclass(frozen=True)
class Focus:
    at: tuple = ()
    widths: tuple = ()
    bridge: bool = True
    method: str = "joint"
    benefit: float = 1.0
    price: float = 0.0
    minimum: tuple = ()
    flank: int = 5
    temperature: float = 1.7

    def __post_init__(self):
        if not (
            self.method in ("joint", "peak", "center", "narrow")
            and len(self.at) == len(self.widths)
            and all(type(t) is int and 0 <= t < 12 for t in self.at)
            and list(self.at) == sorted(set(self.at))
            and all(
                len(w) >= 1 and min(w) > 0 and all(type(x) is int for x in w) for w in self.widths
            )
            and (not self.minimum or len(self.minimum) == len(self.at))
            and (self.method in ("joint", "narrow") or all(len(w) == 1 for w in self.widths))
            and (self.method != "narrow" or list(self.at) == [0] and not self.bridge)
            and self.temperature > 0
            and self.price >= 0
            and self.benefit >= 0
            and self.flank >= 0
        ):
            raise ValueError("Check layer boundaries and window menus")

    def get(self, logits):
        if not self.at:
            return np.empty((0, 4))
        widths = self.widths
        heights = np.diff([*self.at, 12])
        if self.method in ("joint", "narrow"):
            return extension("focus_path").path(
                logits,
                widths,
                heights.tolist(),
                [self.flank] * len(heights),
                self.benefit,
                self.price,
                self.minimum or [0.0] * len(self.at),
                30,
                self.temperature,
            )
        n = len(logits)
        if self.method == "peak":
            a = np.arange(n)[:, None]
            b = a + np.arange(min(30, n))
            weight = np.where(b < n, logits[:, 0, None] + logits[b.clip(max=n - 1), 1], -np.inf)
            loc, delta = np.unravel_index(weight.argmax(), weight.shape)
            twice = 2 * int(loc) + int(delta) + 1
        else:
            twice = n
        lo, hi = 0, n
        out = []
        for (size,) in widths:
            count = min(hi - lo, size)
            lo = max(lo, min((twice - count) // 2, hi - count))
            hi = lo + count
            out.append((lo, hi, -1.0, 0.0))
        return np.array(out)


@dataclass
class Layout:
    ids: np.ndarray
    types: np.ndarray
    cuts: dict
    regions: np.ndarray
    shapes: np.ndarray
    paid: int
    transitions: np.ndarray
    fraction: np.ndarray


def round_width(size):
    return ((int(np.max(size)) + 7) // 8) * 8


def pack(work, logits, rule):
    """Preserve CLS, the whole question and both separators under correlated token deletions."""
    n = len(work)
    if n == 0 or len(logits) != n:
        raise ValueError("Check input batch")
    lengths = np.array([len(row[0]) for row in work])
    width = round_width(lengths)
    ids = np.zeros((n, width), "i")
    types = np.zeros_like(ids)
    regions = np.empty((n, 5), "i")
    paths = np.empty((n, len(rule.at), 4))
    for j, (row, ty, spans) in enumerate(work):
        [(start, end, rank, offset)] = spans
        size = end - start
        if not (
            0 < start < end == len(row) - 1
            and len(ty) == len(row)
            and offset >= 0
            and offset + size <= len(logits[j])
            and row[-1] == 102
        ):
            raise ValueError("Check original source offsets")
        ids[j, : len(row)] = row
        types[j, : len(ty)] = ty
        regions[j] = [j, start, end, rank, offset]
        paths[j] = rule.get(logits[j][offset : offset + size])
    loc = np.zeros(n, "i")
    cuts = {}
    shapes = np.full(12, width, "i")
    transition = np.full(12, width, "i")
    a = regions[:, 1].copy()
    old = regions[:, 2].copy()
    for col, t in enumerate(rule.at):
        left, right = paths[:, col, :2].astype("i").T
        new = a + right - left
        if np.any((left < loc) | (new <= a) | (right > loc + old - a)):
            raise ArithmeticError("Non-nested path")
        width = round_width(new + 1)
        pos = np.arange(width, dtype="i")[None, :]
        keep = np.where(pos < a[:, None], pos, pos + (left - loc)[:, None])
        keep = np.where(pos == new[:, None], old[:, None], keep)
        valid = pos <= new[:, None]
        keep = np.where(valid, keep, 0).astype("i")
        if rule.method == "narrow":
            ids = np.where(valid, np.take_along_axis(ids, keep, 1), 0)
            types = np.where(valid, np.take_along_axis(types, keep, 1), 0)
        else:
            cuts[t] = (keep, valid)
        shapes[t:] = width
        transition[t + int(rule.bridge) :] = width
        regions[:, 4] += left - loc
        regions[:, 2] = new
        loc, old = left, new
    return Layout(ids, types, cuts, regions, shapes, int(lengths.sum()), transition, paths[:, :, 2])


def accounting(layout):
    """Count transformer-token work separately for feed-forward, QKV and attention."""
    n = len(layout.ids)
    a = layout.shapes.astype("int64")
    b = layout.transitions.astype("int64")
    depth = layout.fraction.shape[1]
    measured = depth and np.all(layout.fraction[:, -1] >= 0)
    return dict(
        pairs=n,
        raw=layout.paid,
        padded=n * layout.ids.shape[1],
        states=int(n * a.sum()),
        qkv=int(n * b.sum()),
        dots=int(n * (a @ b)),
        # Units in d^2. Two d x 4d layers, output d x d and one full QKV.
        linear=int(n * (9 * a.sum() + 3 * b.sum())),
        front=int(n * b[0]),
        peak=int(n * b.max()),
        final=int(n * a[-1]),
        measured=n if measured else 0,
        captured=float(layout.fraction[:, -1].sum()) if measured else 0.0,
    )
