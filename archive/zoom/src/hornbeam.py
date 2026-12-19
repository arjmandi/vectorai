"""Passage residual fields on exactly the original sparse positions. No labels."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from .aspen import WIDTH, Route, multiply
from .data import CACHE
from .poplar import fees
from .rowan import check

HOME = CACHE / "hornbeam"
RATES = (0.25, 0.375)
EARLY = (1, 3, 5)
LATE = (7, 9)
DEPTHS = (*EARLY, *LATE)
METHODS = ("masked", "document", "mean", "nearest", "half", "harmonic", "fresh")
PRIMARY = ("harmonic", "half")
DIRECT = ("masked", "document", "mean", "nearest")
MENU = tuple(product(DEPTHS, RATES, METHODS))
SEED = 384211


def key(depth, rate, method):
    check((depth, rate, method) in MENU)
    return f"{method}_d{depth}_r{round(1000 * rate)}"


def conductors(n, kept):
    """Sparse harmonic measure on every skipped index. A free end has one neighbor."""
    active = np.asarray(kept)
    check(n >= 1 and active.ndim == 1 and active.dtype.kind in "iu" and len(active) > 0)
    check(active[0] >= 0 and active[-1] < n and (np.diff(active.astype(int)) > 0).all())
    req = np.ones(n, bool)
    req[active] = False
    missing = np.flatnonzero(req)
    k = active.searchsorted(missing)
    i = np.maximum(0, k - 1)
    j = np.minimum(len(active) - 1, k)
    dist = active[j] - active[i]
    proportion = np.divide(missing - active[i], np.maximum(1, dist))
    proportion = np.where(i == j, 0.0, proportion)
    check(((proportion >= 0) & (proportion <= 1)).all())
    return missing, i, j, proportion


@dataclass(frozen=True)
class Patch:
    live: np.ndarray
    word: np.ndarray
    source: np.ndarray
    target: np.ndarray
    removed: np.ndarray
    a: np.ndarray
    b: np.ndarray
    t: np.ndarray
    index: np.ndarray
    available: np.ndarray
    fallback: np.ndarray

    @classmethod
    def make(cls, pack, path, doc_start, doc_length, depth):
        check(depth in DEPTHS and len(doc_start) == len(doc_length) == len(pack.ids))
        live = path.first if depth < 6 else path.final
        lookup = path.early if depth < 6 else path.late
        route = Route.make(pack, lookup, live)
        check((doc_length >= pack.length).all() and (doc_start >= 0).all())
        fallback = doc_length != pack.length
        word = np.take_along_axis(pack.doc, lookup, axis=1) & live
        check(word.any(1).all())
        source = np.where(word, lookup - pack.begin[:, None] + doc_start[:, None], 0)
        missing = pack.doc & ~route.fresh & ~fallback[:, None]
        count = missing.sum(1)
        n, w = live.shape
        m = 8 * max(1, (int(count.max()) + 7) // 8)
        target = np.zeros((n, m), "i")
        a = np.zeros_like(target)
        b = np.zeros_like(target)
        fraction = np.zeros((n, m), "f")
        pull = np.where(route.fresh, route.index, 0).astype("i")
        for r in range(n):
            if fallback[r]:
                continue
            j = np.flatnonzero(word[r])
            words = lookup[r, j] - pack.begin[r]
            absent, left, right, ratio = conductors(pack.length[r], words)
            h = len(absent)
            check(
                h == count[r] and np.array_equal(absent + pack.begin[r], np.flatnonzero(missing[r]))
            )
            target[r, :h] = absent + doc_start[r]
            a[r, :h], b[r, :h] = j[left], j[right]
            fraction[r, :h] = ratio
            pull[r, absent + pack.begin[r]] = w + np.arange(h)
        available = route.fresh | missing
        check(np.all(available[~fallback] == pack.valid[~fallback]))
        check(np.array_equal(available.sum(1), live.sum(1) + count))
        check(pull.max() < w + m and pull.min() >= 0 and np.array_equal((pull >= w), missing))
        check(max(source.max(), target.max()) < 2**31)
        active = np.arange(m) < count[:, None]
        return cls(
            live,
            word,
            source.astype("i"),
            target,
            active,
            a,
            b,
            fraction,
            pull,
            available,
            fallback,
        )

    def verify(self, pack, path, tokens):
        v = path.early if self.live is path.first else path.late
        check(
            np.array_equal(
                tokens[self.source[self.word]], np.take_along_axis(pack.ids, v, axis=1)[self.word]
            )
        )
        mask = self.index >= self.word.shape[1]
        check(np.array_equal(tokens[self.target[self.removed]], pack.ids[mask]))
        return self

    def originals(self):
        """Positions in the joint calculation for auditing recovered states."""
        result = np.zeros_like(self.target)
        i, j = np.where(self.index >= self.word.shape[1])
        result[i, self.index[i, j] - self.word.shape[1]] = j
        return result


def estimate(states, changes, patch, method):
    """Float64 reference against which to check the device's interpolation rule."""
    b = np.asarray(states, float)
    residual = np.asarray(changes, float)
    if method == "document":
        return b.copy()
    if method == "mean":
        shift = np.where(patch.word[:, :, None], residual, 0.0).sum(1) / patch.word.sum(
            1, keepdims=True
        )
        return b + shift[:, None]
    check(method in ("nearest", "half", "harmonic"))
    t = patch.t[:, :, None].astype(float)
    if method == "nearest":
        t = (t > 0.5).astype(float)
    l0 = np.take_along_axis(residual, patch.a[:, :, None], axis=1)
    r = np.take_along_axis(residual, patch.b[:, :, None], axis=1)
    return b + (0.5 if method == "half" else 1.0) * ((1 - t) * l0 + t * r)


def write_bill(batch, depth, width):
    n = np.asarray(batch, dtype="i8") + 3
    check(n.max() <= width and 1 <= depth <= 12)
    return int(multiply(depth * n, depth * n * n, 0).sum()), int(
        multiply(depth * width, depth * width * width, 0) * len(n)
    )


def cost(pack, path, patch, depth, method):
    """Count complete reader arithmetic, plus the separate paid reference if requested."""
    check(method in METHODS and depth in DEPTHS)
    base = fees(pack, path, "both", "heat")
    out = {}
    early = path.first.sum(1).astype("i8")
    late = path.final.sum(1).astype("i8")
    for p in ("", "padded_"):
        pad = bool(p)
        w, h, k, m = (
            [
                np.full(len(pack.ids), z.shape[1], dtype="i8")
                for z in (pack.ids, path.first, path.final, patch.target)
            ]
            if pad
            else [pack.bill.astype("i8"), early, late, patch.removed.sum(1)]
        )
        live = h if depth < 6 else k
        # The device projects the complete padded restoration slab and computes attention
        # over original columns. The ideal count compresses away invisible and masked slots.
        send = m if pad or method not in ("masked",) else m * 0
        pair = live * (w - live) if pad else live * send
        extra = 2 * WIDTH * (WIDTH * send + pair)
        reference = multiply(depth * w, depth * w * w, 0) if method == "fresh" else w * 0
        element = w * 0
        if method == "mean":
            element = live * WIDTH if pad else patch.word.sum(1) * WIDTH
        if method in ("harmonic", "half"):
            element = m * WIDTH * (1 + int(method == "half"))
        # Measured runs also compute the unmodified model. Copy its direct answer for
        # truncated pairs. Conservatively bill a second whole read for the fallback.
        repeat = base[p + "mac"] * patch.fallback
        out[p + "mac"] = base[p + "mac"] + extra + reference + element + repeat
        out[p + "extra"] = extra
        out[p + "element"] = element
        out[p + "reference"] = reference
        out[p + "fallback"] = repeat
        out[p + "baseline"] = base[p + "mac"]
        out[p + "full"] = base[p + "full"]
    check((out["mac"] <= out["padded_mac"]).all())
    return out
