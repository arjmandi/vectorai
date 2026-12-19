"""Observations available before a sentence is removed. No annotation or re-reading."""

from dataclasses import dataclass

import numpy as np

from .edge_data import pairs
from .edge_features import TYPES, partition
from .edge_law import reverse_order
from .occlusion import PROPOSE, THRESHOLD
from .occlusion_field import FAMILIES

D = 96
BANDS = ((0, 4), (4, 8), (8, 12), (11, 12))
DEPTHS = (0, 1, 3, 6)
SCHEMES = {
    "plain": ("base",),
    "focus": ("base", "focus"),
    "mass": ("base", "focus", "mass"),
    "first": ("base", "focus", "mass", "first"),
    "motion": ("base", "focus", "mass", "motion"),
    "field": ("base", "focus", "mass", "motion", "signed"),
}


@dataclass
class Panel:
    costs: dict
    ptr: np.ndarray
    keys: np.ndarray
    columns: dict

    @property
    def size(self):
        return len(self.ptr) - 1

    def group(self):
        return np.repeat(np.arange(self.size), np.diff(self.ptr))

    def add(self, x):
        if len(x) != len(self.keys):
            raise ValueError("Check number of proposed claims")
        return np.bincount(self.group(), weights=x, minlength=self.size)

    @property
    def raw(self):
        return self.columns["base.margin"]

    def matrix(self, name, extra=None):
        components = SCHEMES[name]
        keys = [k for k in self.columns if k.split(".", 1)[0] in components]
        fields = [self.columns[k] for k in keys]
        if extra is not None:
            if extra.shape != self.raw.shape or not np.isfinite(extra).all():
                raise ValueError("Bad optional prediction")
            fields.extend(
                (extra, extra - self.raw, np.abs(extra - self.raw), np.abs(extra - THRESHOLD))
            )
            keys.extend(("reread", "step", "size", "updated"))
        return tuple(keys), np.ascontiguousarray(np.column_stack(fields), dtype="f")

    def check(self):
        if (
            self.ptr[0] != 0
            or self.ptr[-1] != len(self.keys)
            or np.any(np.diff(self.ptr) < 0)
            or any(len(x) != self.size for x in self.costs.values())
            or any(len(x) != len(self.keys) for x in self.columns.values())
            or not all(np.isfinite(x).all() for x in self.columns.values())
            or np.any(self.raw <= PROPOSE)
        ):
            raise ValueError("Incorrect feature geometry")
        return self


def combine(panels):
    if not panels or any(
        p.columns.keys() != panels[0].columns.keys() or p.costs.keys() != panels[0].costs.keys()
        for p in panels
    ):
        raise ValueError("Mismatched panels")

    def join(name):
        return {
            k: np.concatenate([getattr(p, name)[k] for p in panels])
            for k in getattr(panels[0], name)
        }

    sizes = np.concatenate([np.diff(p.ptr) for p in panels])
    return Panel(
        join("costs"),
        np.r_[0, np.cumsum(sizes)],
        np.concatenate([p.keys for p in panels]),
        join("columns"),
    )


def mentions(record):
    """Visible mentions alone. A mention removed from the source may have a surviving alias."""
    count = np.zeros((len(record.locations), 1 + max(record.lines)), "i")
    for e, row in enumerate(record.locations):
        for k in row:
            s = record.lines[k]
            if s < 0:
                raise ValueError("Entity at a reserved position")
            count[e, s] += 1
    return count


def summarize(terms, heads, tails):
    """Collapse all layer and head summaries before looking up rows."""
    out = {}
    if terms.shape[2:] != (12, 4, 2):
        raise ValueError("Twelve layers with four measures and two summaries expected")
    for start, stop in BANDS:
        band = terms[:, :, start:stop]
        center = band[..., 0].mean(2)
        peak = band[..., 1].max(2)
        for k, family in enumerate(FAMILIES):
            for side, index in (("sub", heads), ("obj", tails)):
                key = f"{family}.{side}_{start}"
                out[key] = center[index[0], index[1], k]
                out[key + "_max"] = peak[index[0], index[1], k]
    return out


def opportunities(article, block, initial, curve, number, offset, include_motion=True, limit=None):
    """Propose every surviving original margin above the source-only floor."""
    n = len(block.locations)
    if initial.shape != (n * (n - 1), D) or not np.isfinite(initial).all():
        raise ValueError("Bad inventory")
    lines = np.asarray(block.lines)
    selected, sizes = np.unique(lines[lines >= 0], return_counts=True)
    if not np.array_equal(selected, curve.lines) or curve.shared.shape != (
        len(selected),
        len(initial),
    ):
        raise ValueError("Unaligned fields")
    total = mentions(block)
    lost = total[:, selected].T
    counts = total.sum(1)
    left = counts[None] - lost
    keep = left > 0
    alive = keep.sum(1)
    h, t = pairs(n)
    pairs0, rel0 = np.nonzero(initial > PROPOSE)
    permitted = keep[:, h[pairs0]] & keep[:, t[pairs0]]
    m = len(selected) if limit is None else min(len(selected), limit)
    row, col = np.nonzero(permitted[:m])
    ptr = np.r_[0, permitted[:m].sum(1).cumsum()]
    k = pairs0[col]
    relation = rel0[col]
    i, j = h[k], t[k]
    keys = (k + offset) * D + relation
    if len(keys) and (keys.min() < 0 or keys.max() >= 2**31):
        raise OverflowError("Key width")
    base = initial[k, relation]
    other = initial[pairs0].copy()
    other[np.arange(len(pairs0)), rel0] = -1e4
    rival = other.max(1)[col]
    rev = initial[reverse_order(n)[pairs0]]
    changes = np.diff(ptr)
    positive = initial > THRESHOLD
    costs = dict(
        article=np.full(m, number),
        fold=np.full(m, partition(article.title)),
        sentence=selected[:m],
        original=np.full(m, len(lines)),
        remain=len(lines) - sizes[:m],
        pairs=(alive * (alive - 1))[:m],
    )
    fields = dict(
        margin=base,
        distance=np.abs(base - THRESHOLD),
        relation=relation,
        alternative=rival,
        rival=rival - base,
        inverse=rev.max(1)[col],
        inverse_same=rev[col, relation],
        others=(other > THRESHOLD).sum(1)[col],
        frequency=positive.sum(0)[relation],
        size=np.full(len(row), n),
        total=np.full(len(row), positive.sum()),
        visible=changes[row],
        lines=np.full(len(row), len(selected)),
        position=selected[row],
        fractional=row / len(selected),
        words=sizes[row],
        fraction=sizes[row] / len(lines),
        missing=n - alive[row],
        removed=lost.sum(1)[row],
        tokens=np.full(len(row), len(lines)),
    )
    covered = total > 0
    joint = (covered[h[pairs0]] & covered[t[pairs0]]).sum(1)
    fields["together"] = joint[col]
    fields["both"] = (lost[row, i] > 0) & (lost[row, j] > 0)
    # Entity type is supplied with each original mention. Ignore hidden mentions.
    types = np.full(n, -1, "i")
    for e in np.flatnonzero(counts):
        m = min(article.entities[e], key=lambda v: (v.sentence, v.start))
        if total[e, m.sentence] < 1:
            raise ValueError("The first mention of a visible entity must be present")
        if m.kind in TYPES:
            types[e] = TYPES.index(m.kind)
    for name, a in (("sub", i), ("obj", j)):
        fields[name + "_type"] = types[a]
        fields[name + "_count"] = counts[a]
        fields[name + "_gone"] = lost[row, a]
        fields[name + "_left"] = left[row, a]
        fields[name + "_ratio"] = lost[row, a] / counts[a]
        fields[name + "_lines"] = covered.sum(1)[a]
        fields[name + "_order"] = a
        fields[name + "_distance"] = np.where(
            covered[a], np.abs(selected[row, None] - np.arange(covered.shape[1])), 9999
        ).min(1)
    data = {"base." + s: a for s, a in fields.items()}
    w = curve.shared
    mass = w[row, k]
    high = w.max(0)[k]
    data["focus.mass"] = mass
    data["focus.maximum"] = high
    data["focus.favorite"] = mass == high
    data["focus.relative"] = mass / high.clip(min=1e-8)
    data["focus.second"] = np.partition(w, -2, axis=0)[-2, k] if len(w) > 1 else np.zeros(len(row))
    if include_motion:
        data.update(summarize(curve.fields, (row, i), (row, j)))
    columns = {s: np.asarray(x, "f") for s, x in data.items()}
    return Panel(costs, ptr, keys.astype("i"), columns).check()
