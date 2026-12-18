"""Trace repeated inputs in the two original length-sorted evaluation passes."""

from dataclasses import dataclass

import numpy as np

from .guten import check
from .myrtle import batches
from .myrtle_data import Panel


@dataclass
class Schedule:
    panel: Panel
    base: int
    width: np.ndarray
    batch: np.ndarray

    @classmethod
    def reconstruct(cls, old, more):
        length = np.r_[old.length, more.length]
        base = len(old.length)
        union = Panel(
            np.r_[old.ids, more.ids],
            np.r_[old.ptr, more.ptr[1:] + len(old.ids)],
            np.arange(len(length)),
        )
        check(np.array_equal(length, union.length))
        w, b = np.zeros((2, len(length)), "i")
        for off, p in ((0, old), (base, more)):
            for ix in batches(p.length):
                b[ix + off], w[ix + off] = p.inputs(ix)[0].shape
        check((w >= length).all() and (w % 8 == 0).all() and ((0 < b) & (b <= 16)).all())
        return cls(union, base, w, b)

    @property
    def minimum(self):
        return 8 * ((self.panel.length + 7) // 8)

    @property
    def redo(self):
        return (self.batch < 16) | (self.width != self.minimum)

    def inputs(self):
        p = self.panel
        index = {}
        for j in range(len(p.length)):
            key = p.ids[p.ptr[j] : p.ptr[j + 1]].tobytes()
            index.setdefault(key, []).append(j)
        return list(index.values())

    def bounds(self):
        for orig in (True, False):
            sub = (np.arange(len(self.width)) < self.base) == orig
            yield dict(
                source="old" if orig else "extra",
                n=int(sub.sum()),
                wide=int((sub & (self.width > self.minimum)).sum()),
                short_batch=int((sub & (self.batch != 16)).sum()),
                redo=int((sub & self.redo).sum()),
            )


def flatten(lookup, scores, n):
    check(scores.shape == lookup.shape + (3,))
    flat = np.full((n, 3), np.nan, dtype=scores.dtype)
    flat[lookup] = scores
    check(np.isfinite(flat).all() and np.array_equal(flat[lookup], scores))
    return flat


def profile(groups, scores, width, batch):
    check(np.isfinite(scores).all() and len(scores) == len(width) == len(batch))
    p = {}
    out = []
    for group in groups:
        ix = np.asarray(group, int)
        z = scores[ix].astype("d")
        delta = np.ptp(z, axis=0).max()
        n = len(ix)
        shapes = {}
        for j in ix:
            shapes.setdefault((width[j], batch[j]), []).append(j)
        same = 0.0
        disagreed = False
        for items in shapes.values():
            if len(items) >= 2:
                s = scores[items].astype("d")
                same = max(same, float(np.ptp(s, axis=0).max()))
                disagreed |= bool(np.ptp(s.argmax(1)) > 0)
        out.append(
            [
                n,
                n > 1,
                n if n > 1 else 0,
                len(set(width[ix])) > 1,
                len(shapes) > 1,
                delta > 0,
                delta > 0 and len(set(width[ix])) > 1,
                np.ptp(z.argmax(1)) > 0,
                same > 0,
                disagreed,
                delta,
                same,
            ]
        )
    a = np.array(out, "d")
    names = (
        "rows duplicate_keys duplicate_rows mixed_width mixed_shape changed changed_mixed_width"
        " flips same_shape_changed same_shape_flips"
    ).split()
    p["keys"] = len(out)
    p.update(zip(names, map(int, a[:, :-2].sum(0)), strict=True))
    p.update(max_logit=float(a[:, -2].max()), within_shape=float(a[:, -1].max()))
    return p
