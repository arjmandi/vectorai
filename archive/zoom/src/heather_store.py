"""Sealed, addressable word observations for attention probes. No labels or new model calls."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from .guten import check
from .heather_bank import HOME
from .heather_flow import BANDS, PROBES, TERMS
from .tulip import digest

SHAPE = (BANDS, len(PROBES), len(TERMS))
SCALE = 512.0
REL = 2.0**-11
ABS = 2.0**-34
PROBS = (0, 1, 7)


def path(book, depth):
    return HOME / f"word_{int(book)}_{int(depth)}.npz"


def encode(y):
    # All operations through the last pooling step precede quantization.
    check(y.ndim == 4 and y.shape[1:] == SHAPE and len(y) >= 2)
    check(np.isfinite(y).all() and (y >= 0).all() and (y <= 64).all())
    check((y[..., 4] <= y[..., 5]).all() and (y[..., 5] <= y[..., 6]).all())
    check(np.max(abs(y.astype("d").sum(axis=0)[..., list(PROBS)] - 1)) < 5e-5)
    z = (y.astype("d") * SCALE).astype("<f2")
    r = decode(z).astype("d")
    change = np.abs(r - y)
    check((change <= REL * y + ABS).all())
    return z


def decode(z):
    check(z.dtype == np.dtype("<f2") and z.ndim == 4 and z.shape[1:] == SHAPE)
    check(np.isfinite(z).all() and (z >= 0).all())
    return z.astype("f") / SCALE


def check_mass(piece):
    check(
        len(piece) >= 2
        and (piece[..., 4] <= piece[..., 5]).all()
        and (piece[..., 5] <= piece[..., 6]).all()
    )
    p = piece.astype("d").sum(axis=0)[..., list(PROBS)]
    bound = 5e-5 + REL * (1 + 5e-5) + ABS * len(piece)
    peak = float(np.max(abs(p - 1)))
    check(peak <= bound)
    return peak


def stream_sha(items):
    h = sha256()
    for x in items:
        v = np.ascontiguousarray(x)
        h.update(str((v.shape, v.dtype.str)).encode("ascii") + b"\0")
        h.update(memoryview(v).cast("B"))
    return h.hexdigest()


@dataclass
class Store:
    ranks: np.ndarray
    positions: np.ndarray
    ptr: np.ndarray
    code: np.ndarray

    def pairs(self):
        return self.ranks.size

    def part(self, i, j):
        n, k = self.ranks.shape
        check(0 <= i < n and 0 <= j < k)
        return slice(int(self.ptr[k * i + j]), int(self.ptr[k * i + j + 1]))

    def item(self, i, j):
        return decode(self.code[self.part(i, j)])

    def tables(self):
        return dict(ranks=self.ranks, positions=self.positions, ptr=self.ptr, code=self.code)

    def verify(self, bank):
        check(np.array_equal(self.ranks, bank.ranks) and self.ranks.ndim == 2)
        check(np.array_equal(self.positions, np.unique(self.ranks)))
        n, k = self.ranks.shape
        check(self.ptr.dtype == np.dtype("i8") and self.ptr.shape == (1 + n * k,))
        check(
            self.ptr[0] == 0 and self.ptr[-1] == len(self.code) and (np.diff(self.ptr) >= 2).all()
        )
        check(self.code.shape == (int(self.ptr[-1]), *SHAPE))
        peak = 0.0
        for j in range(len(bank.keys)):
            count = bank.prefix(j).count
            old = None
            for q, r in bank.association(j):
                z = self.item(q, r)
                check(len(z) == count + 1)
                peak = max(peak, check_mass(z))
                if old is not None:
                    check(np.array_equal(old, z[..., 1]))
                old = z[..., 1].copy()
        return peak


def combine(bank, records):
    n, k = bank.ranks.shape
    check(set(records) == {(i, j) for i in range(n) for j in range(k)})
    pieces = [records[i, j] for i in range(n) for j in range(k)]
    t = Store(
        bank.ranks.copy(),
        bank.keys.copy(),
        np.cumsum([0, *map(len, pieces)], dtype="i8"),
        np.concatenate(pieces, axis=0),
    )
    t.verify(bank)
    return t


def unpack(file, bank, expected):
    check(digest(Path(file)) == expected)
    with np.load(file, allow_pickle=False) as data:
        t = Store(**dict(data))
    t.verify(bank)
    return t


def agreement(y, z):
    x = decode(z).astype("d")
    b = y.astype("d")
    e = np.abs(x - b)
    top = x[:-1].mean(axis=1).argmax(0) != b[:-1].mean(axis=1).argmax(0)
    return dict(
        values=b.size,
        zeros=int((b == 0).sum()),
        underflow=int(((x == 0) & (b > 0)).sum()),
        top_actual=int(top[0, 0]),
        top_fixed=int(top[0, 1]),
        top_rise=int(top[0, 2]),
        top_peak=int(top[0, 6]),
        top_area=int(top[0, 7]),
        largest=float(e.max()),
        absolute=float(e.sum()),
        change2=float((e * e).sum()),
        original2=float((b * b).sum()),
        mass=check_mass(x),
    )


def summary(rows):
    ways = {
        k: sum(z[k] for z in rows)
        for k in (
            "values",
            "zeros",
            "underflow",
            "top_actual",
            "top_fixed",
            "top_rise",
            "top_peak",
            "top_area",
            "absolute",
            "change2",
            "original2",
        )
    }
    ways.update({k: max(z[k] for z in rows) for k in ("largest", "mass")})
    return ways


# These compare unrounded and stored word leaders across all retrieved passages.
CHANNELS = ("raw", "sage", "rise", "symmetric", "peak2", "peak4", "peak16", "area")


def baseline(a):
    s = a[:-1, :, 0].astype("d").mean(axis=1)
    s[:, 1] = s[:, 0] - s[:, 1]
    return s


def box(z):
    """Enclose real averages using directed expansion after each arithmetic step."""
    x = decode(z)[:-1, :, 0].astype("d")
    # r +/- ABS are exact binary64, because r = k * 2^-33 with k <= 2^39.
    lo = np.maximum(0.0, np.nextafter((x - ABS) / (1 + REL), -np.inf))
    hi = np.nextafter((x + ABS) / (1 - REL), np.inf)
    lower = lo[:, 0].copy()
    upper = hi[:, 0].copy()
    for b in range(1, BANDS):
        lower = np.nextafter(lower + lo[:, b], -np.inf)
        upper = np.nextafter(upper + hi[:, b], np.inf)
    lower /= BANDS
    upper /= BANDS
    # Channel 1 represents the contrast, so subtract in the opposite direction.
    other = np.nextafter(lower[:, 0] - upper[:, 1], -np.inf)
    upper[:, 1] = np.nextafter(upper[:, 0] - lower[:, 1], np.inf)
    lower[:, 1] = other
    return lower, upper


def measures(raw, z, length):
    check(length >= 1 and type(length) is int)
    v = baseline(raw)
    stored = baseline(decode(z))
    lo, hi = box(z)
    check((lo <= v).all() and (hi >= v).all())
    return np.stack(
        (
            v * length,
            stored * length,
            np.nextafter(lo * length, -np.inf),
            np.nextafter(hi * length, np.inf),
        ),
        axis=0,
    )


def winners(values):
    orig, rounded, low, high = values
    check(orig.shape[0] > 0 and orig.shape[1] == len(CHANNELS))
    check((low <= orig).all() and (high >= orig).all())
    a = orig.argmax(axis=0)
    b = rounded.argmax(axis=0)
    idx = np.arange(len(CHANNELS))
    competitor = high.copy()
    competitor[b, idx] = -np.inf
    certain = low[b, idx] > competitor.max(axis=0)
    changed = a != b
    check(not (certain & changed).any())
    return changed, certain


def report(scores, shape):
    answers = []
    for i in range(shape[0]):
        v = np.concatenate([scores[i, j] for j in range(shape[1])], axis=1)
        answers.append(winners(v))
    changed, certain = np.stack(answers).sum(axis=0)
    return {
        f"{kind}_{name}": int(x)
        for kind, a in (("change", changed), ("certain", certain))
        for name, x in zip(CHANNELS, a, strict=True)
    }
