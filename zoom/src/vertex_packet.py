"""Write and read a complete support-function record with no source-vector dependency."""

import struct
from dataclasses import dataclass

import numpy as np

from . import vertex_columns as columns
from . import vertex_texture as texture
from .vertex_atlas import V, calibrate
from .vertex_bits import (
    STEP,
    Source,
    distribute,
    open_seal,
    pack_edges,
    seal,
    spherical_read,
    spherical_write,
    unpack_edges,
)
from .vertex_data import D
from .vertex_support import Index, Support, direct, directions

MAGIC = b"VLOCAL01"
HEADER = struct.Struct("<8sIIIIIIHBB32s32s")
FIXED = HEADER.size + 32
MAX_RATE = 32


@dataclass(frozen=True)
class Plan:
    rate: int
    context: int
    slopes: int
    marker: int
    levels: int
    nbytes: int


def choose(n, groups, types, edges, stream, rate, context, slope_weight=1.0, marker_ok=True):
    """Use shape alone to choose a rate. The cost model is a training heuristic."""
    if not 1 <= rate <= MAX_RATE or not 1 <= types <= 65535 or not 1 <= groups <= 65535:
        raise ValueError("Check dimensions")
    if context == "extra":
        allowed = max(0, (n * (rate - 3) - 8) // max(1, edges))
        context = max(k for k in (0, 1, *range(3, 15), 26) if k <= allowed)
    fixed = FIXED + stream + 7 * types + 4 * groups + texture.bytes_needed(edges, context)
    best = None
    for mbits in (0, 1, 2, 3, 4, 6, 8) if marker_ok else (0,):
        marker = groups * (4 + mbits * STEP) if mbits else 0
        for slopes in range(48, D * 8 + 1, 12):
            used = fixed + marker + columns.length(groups, slopes)
            units = min(8 * types, (n * rate - used) // STEP)
            if units < 0:
                break
            loss = 0.028 * slope_weight * 0.335 ** (slopes / D) + 0.027 * 0.27 ** (units / types)
            loss += 0.0033 if not mbits else 0.0044 * 0.38**mbits
            size = used + units * STEP
            key = loss, size, slopes, mbits
            if best is None or key < best[0]:
                best = key, Plan(rate, context, slopes, mbits, units, size)
    if best is None:
        raise ValueError("Cannot fit a complete volume at this rate")
    return best[1]


def header(n, groups, types, edges, length, plan, atlas, source):
    if not isinstance(source, bytes) or len(source) != 32:
        raise ValueError("Missing source fingerprint")
    return HEADER.pack(
        MAGIC,
        n,
        groups,
        types,
        edges,
        length,
        plan.rate,
        plan.slopes,
        plan.marker,
        plan.context,
        atlas.key,
        source,
    )


@dataclass
class Layout:
    n: int
    groups: int
    plan: Plan
    source: bytes
    edges: bytes
    body: bytes
    sizes: np.ndarray
    index: object


class Expanded:
    """Reference for finer resolutions. A separate service can decode a subset."""

    def __init__(self, total, centers, g, v, atlas, residual, marker):
        self.groups = total
        self.slots = v
        self.ends = np.r_[0, np.cumsum(np.bincount(g, minlength=total))]
        self.centers = centers
        self.atlas = atlas
        self.residual = residual
        self.marker = marker
        self.table = self.ptr = None

    def rows(self, which):
        ids = np.asarray(which)
        if (
            ids.ndim != 1
            or not len(ids)
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= self.groups
        ):
            raise ValueError("Invalid selected addresses")
        ids = ids.astype(np.int64)
        starts = self.ends[ids]
        counts = self.ends[ids + 1] - starts
        offsets = np.r_[0, np.cumsum(counts)]
        length = 2 if self.marker is not None else 1
        ptr = offsets + np.arange(len(offsets)) * length
        positions = np.arange(offsets[-1]) + np.repeat(starts - offsets[:-1], counts)
        dest = np.arange(offsets[-1]) + np.repeat((np.arange(len(ids)) + 1) * length, counts)
        v = np.zeros((ptr[-1], D), "f")
        if length == 2:
            v[ptr[:-1] + 1] = self.marker[ids]
        for j in range(0, len(dest), texture.DEFAULT):
            s = slice(j, j + texture.DEFAULT)
            a = positions[s]
            v[dest[s]] = self.centers[self.slots[a]] + self.residual.decode(a, self.atlas)
        return v, ptr

    def apply(self, q, gradient=True):
        if self.table is None:
            self.table, self.ptr = self.rows(np.arange(self.groups))
        return direct(q, self.table, self.ptr, gradient)


def reconstruct(r, atlas, n, total, types, g, v, plan):
    # The per-type word code is only used to read the shared dictionary.
    word = r.array("<u2", types)
    sizes = r.array("u1", types)
    if word.max() >= V or sizes.max() > 8 or int(sizes.sum()) != plan.levels:
        raise ValueError("Invalid type directory")
    centers = spherical_read(r, atlas.table[word], atlas.axis, sizes)
    marker = None
    if plan.marker:
        initial = np.broadcast_to(atlas.marker, (total, D))
        marker = spherical_read(r, initial, atlas.axis, plan.marker)
    tex = texture.Texture(r.take(texture.bytes_needed(len(g), plan.context)), len(g), plan.context)
    if plan.context > 1:
        idx = Expanded(total, centers, g, v, atlas, tex, marker)
    else:
        shifts = tex.offsets(slice(None)) if plan.context else None
        idx = Index(total, centers, g, v, atlas.axis, shifts, marker)
    return sizes, idx


def design(
    data,
    n,
    atlas,
    source,
    rate=3,
    context=0,
    slope_weight=1.0,
    marker_ok=True,
    normal=0.8,
    power=0.55,
    gain=0.78,
):
    total = len(data.anchor)
    slots = len(data.codes)
    pairs = len(data.groups)
    if int(np.sum(data.rate)) + 3 * total != n or n < 3 * total + pairs or not 1 <= slots <= pairs:
        raise ValueError("Wrong length for book")
    edges = pack_edges(total, slots, data.groups, data.slots)
    plan = choose(n, total, slots, pairs, len(edges), rate, context, slope_weight, marker_ok)
    start = atlas.table[data.codes]
    d = data.vectors - start
    weights = (np.einsum("ij,ij->i", d, d) + 0.0001) * (data.rate.astype(float) ** power)
    bits = distribute(weights, plan.levels)
    t, centers = spherical_write(data.vectors, start, atlas.axis, bits, atlas.anchor, normal)
    pieces = [data.codes.astype("<u2").tobytes(), bits.tobytes(), t]
    if plan.marker:
        initial = np.broadcast_to(atlas.marker, (total, D))
        pieces.append(
            spherical_write(data.marker, initial, atlas.axis, plan.marker, atlas.anchor, 1.0)[0]
        )
    pieces.append(texture.write_words(data, centers, atlas, plan.context, gain))
    encoded = b"".join(pieces)
    r = Source(encoded)
    sizes, idx = reconstruct(r, atlas, n, total, slots, data.groups, data.slots, plan)
    r.finish()
    head = header(n, total, slots, pairs, len(edges), plan, atlas, source)
    return Layout(n, total, plan, source, edges, head + edges + encoded, sizes, idx)


def serialize(layout, atlas, slopes, bias, pivot):
    if (
        slopes.shape != (layout.groups, D)
        or bias.shape != (layout.groups,)
        or pivot.shape != (D,)
        or not np.isfinite(bias).all()
        or not np.isfinite(pivot).all()
    ):
        raise ValueError("Invalid affine response")
    n = layout.groups
    encoded = columns.axis_code(slopes, atlas, layout.plan.slopes)
    temp = Source(encoded)
    rounded = columns.axis_decode(temp, atlas, n, layout.plan.slopes)
    temp.finish()
    # Keep the mean score exact up to the final stored binary32 intercept.
    shift = bias + rounded.astype(float) @ (atlas.mean.astype(float) - pivot)
    if np.max(np.abs(shift)) > 32:
        raise ValueError("Unstable passage bias")
    raw = seal(layout.body + encoded + shift.astype("<f4").tobytes())
    if len(raw) != layout.plan.nbytes or len(raw) > layout.plan.rate * layout.n:
        raise ArithmeticError("Record cost mismatch")
    return raw


def correction(layout, atlas, data, query, full, reduced, method, ridge):
    """Fit on calibration directions only, without task labels."""
    if method == "original_anchor":
        return serialize(
            layout, atlas, data.anchor, data.anchor.astype(float) @ atlas.mean, atlas.mean
        )
    if full.value.shape != (len(query), layout.groups) or reduced.value.shape != full.value.shape:
        raise ValueError("Missing calibration responses")
    y = full.value - reduced.value
    if method == "mean_only":
        prior = np.zeros_like(data.anchor)
    elif method == "gradient":
        prior = full.slope - reduced.slope
    elif method == "shrink_anchor":
        prior = data.anchor
    elif method == "ordinary":
        prior = np.zeros_like(data.anchor)
    else:
        raise ValueError("Unknown estimator")
    x = query.mean(axis=1, dtype=float)
    if method == "mean_only" or ridge is None:
        slopes, bias, pivot = prior, y.mean(axis=0), x.mean(axis=0)
    else:
        slopes, bias, pivot = calibrate(x, y, prior, ridge)
    return serialize(layout, atlas, slopes, bias, pivot)


@dataclass
class Record:
    n: int
    groups: int
    plan: Plan
    index: object
    slopes: np.ndarray
    bias: np.ndarray
    mean: np.ndarray
    source: bytes

    def affine(self, q):
        return (q.mean(axis=1, dtype=float) - self.mean) @ self.slopes.astype(float).T + self.bias

    def evaluate(self, q):
        directions(q)
        y = self.affine(q)
        if self.index is None:
            return Support(y, None, 0, 0)
        s = self.index.apply(q, False)
        return Support(s.value + y, None, s.opened, s.probes)


def linear(n, atlas, source, rate, q, target, ridge):
    """Rate-constrained purely affine alternative with the same directions."""
    slopes, bias, pivot = calibrate(
        q.mean(1, dtype=float), target.value, np.zeros_like(target.slope), ridge
    )
    g = len(slopes)
    budget = min(D * 8, ((n * rate - FIXED - 7 * D - 4 * g) * 8) // g)
    size = FIXED + columns.length(g, budget) + 4 * g
    plan = Plan(rate, 0, budget, 0, 0, size)
    head = header(n, g, 0, 0, 0, plan, atlas, source)
    layout = Layout(n, g, plan, source, b"", head, np.empty(0, "u1"), None)
    return serialize(layout, atlas, slopes, bias, pivot)


def restore(raw, atlas, expected):
    r = open_seal(raw)
    magic, n, total, types, count, zbytes, rate, slopes, marker, ctx, key, source = HEADER.unpack(
        r.take(HEADER.size)
    )
    if (
        magic != MAGIC
        or key != atlas.key
        or source != expected
        or not 1 <= total <= 65535
        or not 3 * total <= n <= 300 * total
        or not 1 <= rate <= MAX_RATE
        or len(raw) > rate * n
        or marker > 8
        or not 0 < slopes <= D * 8
        or count > n - 3 * total
    ):
        raise ValueError("Wrong record, layout or dictionary")
    if types:
        g, v = unpack_edges(r.take(zbytes), total, types, count)
        used = (
            FIXED
            + zbytes
            + 7 * types
            + texture.bytes_needed(count, ctx)
            + 4 * total
            + columns.length(total, slopes)
            + (total * (4 + marker * STEP) if marker else 0)
        )
        left = len(raw) - used
        if left < 0 or left % STEP:
            raise ValueError("Check refinement size")
        plan = Plan(rate, ctx, slopes, marker, left // STEP, len(raw))
        sizes, idx = reconstruct(r, atlas, n, total, types, g, v, plan)
    else:
        if count or zbytes or marker or ctx:
            raise ValueError("Unexpected linear record")
        plan = Plan(rate, 0, slopes, 0, 0, len(raw))
        idx = None
    a = columns.axis_decode(r, atlas, total, slopes)
    b = r.array("<f4", total)
    r.finish()
    if np.max(np.abs(a)) > 64 or np.max(np.abs(b)) > 32:
        raise ValueError("Bad affine coefficients")
    return Record(n, total, plan, idx, a, b, atlas.mean, source)
