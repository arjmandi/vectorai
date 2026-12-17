"""An external static retriever and exact linear projections of local fields."""

from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np

from .data import CACHE
from .guten import check
from .native import extension
from .voice_encoder import digest

CACHE_DIR = CACHE / "lattice"
PIN = "0925206b12cddc454956c2fb3207a0285bf12701"
HASH = {
    "model.safetensors": "0cfade0e96dff8031d34e52635ef146d9a09652161101a7c7b9510d273b21f26",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
}
RADII = (12, 32, 80)
FLAT = tuple("flat" + str(k) for k in RADII)
WAVE = tuple("wave" + str(k) for k in RADII)


def effective(rho):
    return (1 + rho) ** 3 / ((1 - rho) * (1 + rho * rho))


def match(radius):
    check(0 < radius < 10**6)
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) * 0.5
        if effective(mid) < 2 * radius + 1:
            lo = mid
        else:
            hi = mid
    return (lo + hi) * 0.5


def widths(flat, wave):
    radii = np.array(RADII if flat else (), "i4")
    decay = np.array([match(v) for v in RADII] if wave else (), "d")
    return radii, decay


def length(x):
    return np.sqrt(np.einsum("ij,ij->i", x, x))


def normalize(x):
    norm = length(x)
    return x / np.where(norm == 0, 1, norm)[:, None]


@dataclass(frozen=True)
class Table:
    tokenizer: object
    weights: np.ndarray

    @classmethod
    def load(cls, root=CACHE_DIR):
        from safetensors import safe_open
        from tokenizers import Tokenizer

        for name, expected in HASH.items():
            check(digest(root / name) == expected)
        t = Tokenizer.from_file(str(root / "tokenizer.json"))
        with safe_open(str(root / "model.safetensors"), framework="numpy") as f:
            w = f.get_tensor("embedding.weight")
        check(w.shape == (t.get_vocab_size(), 1024) == (30522, 1024))
        check(w.dtype == np.float32 and w.flags.c_contiguous and np.isfinite(w).all())
        return cls(t, w)

    def batch(self, texts):
        return self.tokenizer.encode_batch(list(texts), add_special_tokens=False)

    def questions(self, texts):
        ids = [t.ids for t in self.batch(texts)]
        n = sum(map(len, ids))
        check(len(ids) > 0 and all(ids))
        raw = np.stack([self.weights[a].sum(axis=0, dtype="d") for a in ids])
        return normalize(raw), dict(pieces=n, padded=n)

    def encode(self, shelf):
        """One tokenizer pass. Angles can be recovered for each unit separately."""
        counts = []
        arrays = []
        for j, t in enumerate(self.batch(shelf.chunks)):
            a, b = shelf.ptr[j : j + 2]
            x = np.asarray(t.ids, "i4")
            offsets = np.asarray(t.offsets, "i4").reshape(-1, 2)
            loc = shelf.end[a:b].searchsorted(offsets[:, 0], side="right")
            check(len(loc) == len(x) and (loc < b - a).all() and (np.diff(loc) >= 0).all())
            check(
                np.all(
                    (shelf.begin[a + loc] <= offsets[:, 0]) & (offsets[:, 1] <= shelf.end[a + loc])
                )
            )
            arrays.append(x)
            counts.append(np.bincount(loc, minlength=b - a))
        ptr = np.cumsum(np.r_[0, np.concatenate(counts)], dtype="i4")
        raw = np.concatenate(arrays)
        types, ids = np.unique(raw, return_inverse=True)
        check(len(types) > 0 and ptr[-1] == len(raw) and len(ptr) == shelf.n + 1)
        return Words(types, ids.astype("i4"), ptr)


@dataclass(frozen=True)
class Words:
    types: np.ndarray
    ids: np.ndarray
    ptr: np.ndarray

    @property
    def bytes(self):
        return self.types.nbytes + self.ids.nbytes + self.ptr.nbytes

    def audit(self, model, shelf):
        raw = self.types[self.ids]
        calls = 0
        for u in range(0, len(shelf.lo), 512):
            texts = [shelf.local(k) for k in range(u, min(len(shelf.lo), u + 512))]
            for i, chunk in enumerate(model.batch(texts), u):
                a, b = self.ptr[shelf.lo[i]], self.ptr[shelf.hi[i]]
                check(raw[a:b].tolist() == chunk.ids, (i, a, b))
                calls += 1
        check(calls == len(shelf.lo))
        return calls


def spans(shelf):
    a = np.concatenate((shelf.ptr[:-1], shelf.lo))
    b = np.concatenate((shelf.ptr[1:], shelf.hi))
    return a, b


def split(x, shelf):
    check(x.ndim == 2 and x.shape[1] == len(shelf.chunks) + len(shelf.lo) and np.isfinite(x).all())
    p = len(shelf.chunks)
    return {"static": x[:, :p], "local": x[:, p:]}


def query(table, words, q):
    check(q.ndim == 2 and q.shape[1] == table.weights.shape[1] and np.isfinite(q).all())
    return np.ascontiguousarray(table.weights[words.types].astype("d") @ q.T)


@dataclass(frozen=True)
class Memory:
    words: Words
    radius: np.ndarray
    rho: np.ndarray
    norm: np.ndarray
    direct: np.ndarray
    scale: np.ndarray

    @classmethod
    def make(cls, model, shelf, flat=True, wave=True):
        lib = extension("radial")
        radii, rho = widths(flat, wave)
        start = clock()
        words = model.encode(shelf)
        t1 = clock()
        w = model.weights[words.types]
        ends = np.ascontiguousarray(shelf.ptr[1:])
        u = lib.sums(w, words.ids, words.ptr, *spans(shelf))
        scale = length(u)
        direct = u / np.where(scale == 0, 1, scale)[:, None]
        t2 = clock()
        norm = (
            lib.norms(w, words.ids, words.ptr, ends, radii, rho)
            if flat or wave
            else np.empty((0, shelf.n), "d")
        )
        stop = clock()
        check(np.isfinite(norm).all() and np.isfinite(direct).all())
        bill = dict(
            tokenize=t1 - start,
            regions=t2 - t1,
            fields=stop - t2,
            write=stop - start,
            pieces=len(words.ids),
            vocabulary=len(words.types),
            words=words.bytes,
            direct=direct.nbytes,
            scale=scale.nbytes,
            norm=norm.nbytes,
            zero=int((scale == 0).sum()),
        )
        return cls(words, radii, rho, norm, direct, scale), bill

    def score(self, shelf, q):
        return split(q @ self.direct.T, shelf)

    def project(self, shelf, z):
        x = extension("radial").projections(z, self.words.ids, self.words.ptr, *spans(shelf))
        return split((x / np.where(self.scale == 0, 1, self.scale)[:, None]).T, shelf)

    def fields(self, shelf, z):
        labels = (FLAT if len(self.radius) else ()) + (WAVE if len(self.rho) else ())
        a, w = extension("radial").peaks(
            z,
            self.words.ids,
            self.words.ptr,
            np.ascontiguousarray(shelf.ptr[1:]),
            self.radius,
            self.rho,
            self.norm,
            np.ascontiguousarray(shelf.right),
        )
        check(a.shape == w.shape == (len(labels), z.shape[1], len(shelf.right)))
        check(np.all((shelf.left <= w) & (w < shelf.right)) and np.isfinite(a).all())
        check(np.max(np.abs(a)) < 1.00000001)
        return dict(zip(labels, a, strict=True)), dict(zip(labels, w, strict=True))
