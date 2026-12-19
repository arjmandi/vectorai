"""Passage probabilities and integrated score responses with explicit source addresses."""

from dataclasses import dataclass

import numpy as np

STEPS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, np.inf)
NAMES = ("t0", "t05", "t1", "t2", "t4", "t8", "t16", "tmax")
DIRECT = "native_mass_t1_flat"
TIED = ("q", "k", "v", "hidden", "input")


def boundaries(ptr, n):
    ptr = np.asarray(ptr)
    if (
        ptr.ndim != 1
        or ptr.dtype.kind not in "iu"
        or len(ptr) < 2
        or ptr[0] != 0
        or ptr[-1] != n
        or (ptr[1:] <= ptr[:-1]).any()
    ):
        raise ValueError("Check contiguous, nonempty address ranges")
    return ptr.astype(np.int64, copy=False)


def blocks(ptr, size):
    """Split only between contiguous units. A single longer unit travels alone."""
    if size < 1:
        raise ValueError("Invalid working set")
    n = len(ptr) - 1
    i = 0
    while i < n:
        j = max(i + 1, np.searchsorted(ptr, ptr[i] + size, side="right") - 1)
        yield slice(i, j), slice(ptr[i], ptr[j]), ptr[i : j + 1] - ptr[i]
        i = j


def weights(tokenized_source, ptr, query_ids):
    ids, asks = np.asarray(tokenized_source), np.asarray(query_ids)
    ptr = boundaries(ptr, len(ids))
    for x in (ids, asks):
        if x.ndim != 1 or x.dtype.kind not in "ui" or not len(x) or x.min() < 0 or x.max() >= 65536:
            raise ValueError("Expected uint16 token codes")
    counts = np.zeros(65536, dtype=np.int64)
    for i, j in zip(ptr[:-1], ptr[1:], strict=True):
        counts[np.unique(ids[i:j])] += 1
    return 1.0 + np.log(len(ptr) / (1 + counts[asks]))


def integrated(logits, ptr):
    """Mean, six integrated tilts and maximum. Shared positive weights never exceed one."""
    x = np.asarray(logits)
    if x.ndim != 2 or x.dtype.kind != "f" or not x.shape[0] or not np.isfinite(x).all():
        raise ValueError("Expected a finite query by token array")
    ptr = boundaries(ptr, x.shape[1])
    start = ptr[:-1]
    n = np.diff(ptr)
    out = np.empty((len(STEPS), len(x), len(n)), dtype=np.float64)
    out[0] = np.add.reduceat(x, start, axis=1, dtype=np.float64) / n
    m = np.maximum.reduceat(x, start, axis=1)
    out[-1] = m
    w = np.repeat(m, n, axis=1)
    np.subtract(x, w, out=w)
    w *= 0.5
    with np.errstate(under="ignore"):
        np.exp(w, out=w)
        for k, t in enumerate(STEPS[1:-1], 1):
            if k > 1:
                np.square(w, out=w)
            sums = np.add.reduceat(w, start, axis=1, dtype=np.float64)
            out[k] = m + np.log(sums / n) / t
    return out


def normalize(logits):
    w = np.exp(logits - logits.max(axis=1, keepdims=True))
    return w / w.sum(axis=1, keepdims=True)


def signals(values, lengths):
    """A passage prior is applied once for each token, before combining the observations."""
    if (
        values.ndim != 3
        or values.shape[0] != len(STEPS)
        or values.shape[2] != len(lengths)
        or np.any(lengths <= 0)
    ):
        raise ValueError("Wrong number of passages or scales")
    offsets = np.log(lengths)
    for t, tag, v in zip(STEPS, NAMES, values, strict=True):
        yield "log_" + tag, v
        if t and np.isfinite(t):
            yield "mass_" + tag, normalize(t * v + offsets)
            yield "equal_" + tag, normalize(t * v)


def pool(x, ptr):
    ptr = boundaries(ptr, len(x))
    return np.add.reduceat(x, ptr[:-1], axis=0, dtype=np.float64) / np.diff(ptr)[:, None]


def cosine(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-12)


@dataclass(frozen=True)
class Addresses:
    doc: np.ndarray
    ask: np.ndarray
    idf: np.ndarray

    def shape(self):
        return len(self.ask) - 1, len(self.doc) - 1

    def check(self, docs, queries):
        if (
            docs.ndim != 2
            or queries.ndim != 2
            or not docs.shape[1]
            or docs.shape[1] != queries.shape[1]
            or self.idf.shape != (len(queries),)
            or np.min(self.idf) <= 0
            or not np.isfinite(self.idf).all()
        ):
            raise ValueError("Check passage keys and query weights")
        return boundaries(self.doc, len(docs)), boundaries(self.ask, len(queries))

    def compute(self, docs, queries, tied=False, doc_block=8192, ask_block=64):
        """One projected pair. Block on document ranges without changing probability units."""
        dptr, qptr = self.check(docs, queries)
        scale = np.sqrt(docs.shape[1]) if tied else 1.0 / np.sqrt(docs.shape[1])
        lengths = np.diff(dptr)
        out = {}
        # The queries are much smaller. Keep these full-precision values in the inner loop.
        q = cosine(queries) if tied else np.asarray(queries, np.float32)
        q = q * np.float32(scale)
        for slots, rows, ptr in blocks(qptr, ask_block):
            values = np.empty((len(STEPS), rows.stop - rows.start, len(lengths)), dtype=np.float64)
            for cols, span, local in blocks(dptr, doc_block):
                src = cosine(docs[span]) if tied else np.asarray(docs[span], np.float32, order="C")
                values[:, :, cols] = integrated(q[rows] @ src.T, local)
            token_w = self.idf[rows, None]
            norm = np.add.reduceat(token_w, ptr[:-1], axis=0)
            for key, x in signals(values, lengths):
                for weight in ("flat", "idf"):
                    name = f"{key}_{weight}"
                    if name not in out:
                        out[name] = np.empty(self.shape(), np.float64)
                    if weight == "flat":
                        y = np.add.reduceat(x, ptr[:-1], axis=0) / np.diff(ptr)[:, None]
                    else:
                        y = np.add.reduceat(x * token_w, ptr[:-1], axis=0) / norm
                    out[name][slots] = y
        return out


def rank(x, k=32):
    if x.ndim != 2 or not (1 <= k <= x.shape[1]) or not np.isfinite(x).all():
        raise ValueError("Invalid score matrix")
    return np.argsort(-x, axis=1, kind="stable")[:, :k].copy()


def families(key):
    """No hidden controls can enter the all-head choice."""
    prefix = key.split("_", maxsplit=1)[0]
    if prefix == "native":
        return ("native", "expanded")
    if prefix == "centered" or prefix.startswith("head"):
        return ("expanded",)
    if prefix not in TIED:
        return ()
    result = ["tied"]
    if prefix == "hidden":
        result.append("hidden")
    if "_tmax_" in key:
        result.append("maximum")
    return tuple(result)


def choose(hits):
    """Development score is (number with a hit at 3, number at 1)."""
    selected = {}
    for family in ("native", "expanded", "tied", "hidden", "maximum"):
        options = [k for k in hits if family in families(k)]
        if not options:
            raise ValueError("Incomplete diagnostic panel")
        selected[family] = min(options, key=lambda k: (-hits[k][0], -hits[k][1], k))
    return selected
