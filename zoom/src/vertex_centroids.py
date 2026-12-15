"""Hierarchical Euclidean centroids as a nonlexical alternative at the same rate."""

import struct
from dataclasses import dataclass, replace

import numpy as np

from .vertex_atlas import V
from .vertex_bits import open_seal, seal
from .vertex_data import FOLDER, D, load, ptr, titles
from .vertex_support import Words, checked, checked_ptr, grouped_sum

COARSE = 192
FINE = 64
PROBES = 4
SEED = 311987
TRAIN_ROWS = 49152
BOOK = FOLDER / "centroids.bin"
FORMAT = struct.Struct("<8sIII")


def closest(x, c, k=1):
    """IDs in ascending distance, then ascending ID in case of ties."""
    if x.ndim != 2 or c.ndim != 2 or x.shape[1] != c.shape[1] or not 1 <= k <= len(c) or not len(x):
        raise ValueError("Check nearest-centroid call")
    half = (c * c).sum(1) * 0.5
    out = np.empty((len(x), k), dtype="i")
    for j in range(0, len(x), 2048):
        s = slice(j, j + 2048)
        d = half - x[s] @ c.T
        for r in range(k):
            i = np.argmin(d, axis=1)
            out[s, r] = i
            if r + 1 < k:
                d[np.arange(len(i)), i] = np.inf
    return out


def lloyd(x, k, epochs, rng):
    c = x[rng.choice(len(x), size=k, replace=len(x) < k)].copy()
    for _ in range(epochs):
        label = closest(x, c)[:, 0]
        n = np.bincount(label, minlength=k)
        sums = grouped_sum(label, x, k)
        update = n > 0
        c[update] = sums[update] / n[update, None]
    return c


def translate(vectors, p):
    x = checked(vectors)
    p = checked_ptr(p, len(x), minimum=3)
    a = 0.5 * (x[p[:-1]] + x[p[1:] - 1])
    marker = x[p[:-1] + 1] - a
    mask = np.ones(len(x), bool)
    mask[p[:-1]] = mask[p[:-1] + 1] = mask[p[1:] - 1] = False
    groups = np.repeat(np.arange(len(a)), np.diff(p) - 3)
    return x[mask] - a[groups], groups, a, marker


@dataclass
class Quantizer:
    coarse: np.ndarray
    small: np.ndarray
    probes: int

    def export(self):
        k, h, d = self.small.shape
        if d != D or self.coarse.shape != (k, D) or not 0 < k * h <= V or not 1 <= self.probes <= k:
            raise ValueError("Check centroid hierarchy")
        head = FORMAT.pack(b"VCENTR01", k, h, self.probes)
        return seal(head + self.coarse.astype("<f2").tobytes() + self.small.astype("<f2").tobytes())

    @classmethod
    def read(cls, raw):
        r = open_seal(raw)
        magic, k, h, probes = FORMAT.unpack(r.take(FORMAT.size))
        if magic != b"VCENTR01" or not 0 < k * h <= V or not 0 < probes <= k:
            raise ValueError("Wrong quantizer header")
        large = r.array("<f2", k * D).astype("f").reshape(k, D)
        c = r.array("<f2", k * h * D).astype("f").reshape(k, h, D)
        r.finish()
        return cls(large, c, probes)

    def bind(self, atlas):
        # The reader uses only the leaf centroids. The padded rows give it
        # exactly the same directory and bit allocator as the lexical reader.
        rows = self.small.reshape(-1, D)
        return replace(atlas, table=np.pad(rows, ((0, V - len(rows)), (0, 0))))

    def assign(self, x):
        k, h, d = self.small.shape
        choices = closest(x, self.coarse, self.probes)
        ids = np.empty(len(x), "i")
        best = np.full(len(x), np.inf, "f")
        all_ids = np.repeat(np.arange(len(x)), self.probes)
        order = np.argsort(choices.ravel(), kind="stable")
        p = np.r_[0, np.cumsum(np.bincount(choices.ravel(), minlength=k))]
        for j in range(k):
            i = all_ids[order[p[j] : p[j + 1]]]
            if not len(i):
                continue
            c = self.small[j]
            a = x[i]
            z = closest(a, c)[:, 0]
            dif = a - c[z]
            dist = np.einsum("ij,ij->i", dif, dif)
            use = dist < best[i]
            ids[i[use]] = j * h + z[use]
            best[i[use]] = dist[use]
        if not np.isfinite(best).all():
            raise ArithmeticError("Unassigned source vector")
        return ids.astype("u2"), best

    def convert(self, vectors, p):
        x, g, a, marker = translate(vectors, p)
        ids, dist = self.assign(x)
        types, label, cnt = np.unique(ids, return_counts=True, return_inverse=True)
        order = np.argsort(-cnt, kind="stable")
        dest = np.argsort(order)[label]
        means = grouped_sum(dest, x.astype(float), len(cnt)) / cnt[order, None]
        keys, v, n = np.unique(g * 65536 + dest, return_inverse=True, return_counts=True)
        averages = grouped_sum(v, x, len(keys)) / n.astype("f")[:, None]
        return (
            Words(
                a,
                marker,
                types[order],
                means.astype("f"),
                cnt[order],
                (keys // 65536).astype("i"),
                (keys % 65536).astype("i"),
                averages,
            ),
            float(np.mean(dist, dtype=float)),
        )


def train(sources, coarse=COARSE, fine=FINE, probes=PROBES, keep=TRAIN_ROWS, log=None):
    if (
        not sources
        or len(set(sources)) != len(sources)
        or not set(sources).issubset(set(titles("train")))
    ):
        raise ValueError("Training titles only")
    rng = np.random.default_rng(SEED)
    sample = np.empty((len(sources), keep, D), "f")
    for j, b in enumerate(sources):
        x, g, a, marker = translate(load(b), ptr(b))
        sample[j] = x[rng.choice(len(x), keep, replace=False)]
        if log is not None:
            log("sample", b, len(x), keep)
    del x
    sample = sample.reshape(-1, D)
    stage = sample[rng.choice(len(sample), min(196608, len(sample)), replace=False)]
    c = lloyd(stage, coarse, 10, rng)
    assignment = closest(sample, c)[:, 0]
    idx = np.argsort(assignment, kind="stable")
    p = np.r_[0, np.cumsum(np.bincount(assignment, minlength=coarse))]
    leaves = np.empty((coarse, fine, D), "f")
    for i in range(coarse):
        rows = sample[idx[p[i] : p[i + 1]]]
        if not len(rows):
            raise ArithmeticError("Empty cluster in training")
        leaves[i] = lloyd(rows, fine, 9, rng)
        if log is not None and (i + 1) % 24 == 0:
            log("build", i + 1, len(rows), fine)
    return Quantizer.read(Quantizer(c, leaves, probes).export())
