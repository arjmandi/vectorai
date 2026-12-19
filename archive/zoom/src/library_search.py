"""Per-volume search. All observations cost one local scan, without book labels."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import orjson
import zstandard as zstd
from scipy import sparse
from scipy.signal import lfilter

from .corroborate import stem
from .index import terms
from .story_signals import STOP

METHODS = ("terms", "static", "dense")
CHANNELS = ("bm", "stem", "tfidf", "rare", "binary", "name", "pair")
DENSE = {"terms": (), "static": ("sse",), "dense": ("sse", "bge", "raw")}
LEVELS = (1, 8, 32, 128, 512)
SIZE = 512


def tokens(text):
    """Plain words, stems and pairs of consecutive stems."""
    w = terms(text)
    v = [stem(t) for t in w if len(t) > 1]
    return w, v, [a + " " + b for a, b in zip(v, v[1:], strict=False)]


def matrix(rows, index, grow):
    ind = []
    ptr = [0]
    values = []
    for row in rows:
        for t, h in Counter(row).items():
            if grow:
                index.setdefault(t, len(index))
            if t in index:
                ind.append(index[t])
                values.append(h)
        ptr.append(len(ind))
    return sparse.csr_matrix((values, ind, ptr), shape=(len(ptr) - 1, len(index)), dtype="f")


def lexical(docs):
    words, stems, pairs = zip(*(tokens(s) for s in docs), strict=True)
    vocab = [{}, {}, {}]
    saved = {}
    for i, seq in enumerate((words, stems, pairs)):
        items = matrix(seq, vocab[i], True)
        size = np.array([len(row) for row in seq], "f")
        m = len(docs)
        df = np.bincount(items.indices, minlength=len(vocab[i]))
        idf = np.log((m + 1) / (df + 0.5)).astype("f")
        inv = idf[items.indices]
        v = items.data
        unit = np.repeat(1.2 * (0.25 + 0.75 * size / max(1.0, size.mean())), np.diff(items.indptr))

        def record(name, data, items=items):
            h = items.copy()
            h.data = data.astype("f")
            saved[name] = h.T.tocsr()

        record(("bm", "stem", "pair")[i], inv * 2.2 * v / (v + unit))
        if i != 1:
            continue
        n = items.copy()
        n.data = (1 + np.log(v)) * (inv + 1)
        radius = np.sqrt(np.maximum(np.asarray(n.power(2).sum(1)).reshape(-1), 1.0e-10))
        record("tfidf", n.data * (inv + 1) / np.repeat(radius, np.diff(items.indptr)))
        record("rare", inv * inv)
        record("binary", inv)
        stop = np.array([0 if t in STOP else 1 for t in vocab[i]], "f")
        record("name", stop[items.indices])
    return vocab, saved


def neighborhood(score, rate):
    """The two directional solutions of ds/dx=(target-s)/rate with zero boundary data."""
    decay = np.exp(-1 / rate)
    x = lfilter([1.0 - decay], [1.0, -decay], score, axis=1)
    y = lfilter([1.0 - decay], [1.0, -decay], score[:, ::-1], axis=1)[:, ::-1]
    # Remove the input point. Only earlier and later paragraphs supply context.
    prev = np.zeros_like(score)
    nxt = np.zeros_like(score)
    prev[:, 1:] = x[:, :-1]
    nxt[:, :-1] = y[:, 1:]
    return prev, nxt


def take(x, ids):
    return np.take_along_axis(x, ids, axis=1)


def order(x, k=None):
    if k is None or k >= x.shape[1] or x.shape[1] < 1800:
        return np.argsort(-x, axis=1, kind="stable")[:, :k]
    # Partition plus a stable cutoff even for large groups of zero lexical scores.
    pivot = -np.partition(-x, k - 1, axis=1)[:, k - 1 : k]
    upper = x > pivot
    chosen = upper | ((x == pivot) & ((x == pivot).cumsum(1) <= k - upper.sum(1, keepdims=True)))
    ids = np.nonzero(chosen)[1].reshape(len(x), k)
    return take(ids, np.argsort(-take(x, ids), axis=1, kind="stable"))


def standard(score):
    return (score - score.mean(1, keepdims=True)) / np.maximum(score.std(1, keepdims=True), 1.0e-6)


@dataclass
class Proposal:
    ids: np.ndarray
    fields: np.ndarray
    names: tuple

    def predict(self, model):
        x = self.fields
        return model.predict(
            x.reshape(-1, x.shape[-1]), prediction_type="RawFormulaVal", thread_count=1
        ).reshape(self.ids.shape)


@dataclass
class MiniBook:
    words: np.ndarray
    vocab: list
    saved: dict
    bank: dict

    @classmethod
    def build(cls, docs, bank):
        if not len(docs) or any(
            np.ndim(v) != 2 or len(v) != len(docs) or not np.isfinite(v).all()
            for v in bank.values()
        ):
            raise ValueError("Check doc encodings")
        vocab, raw = lexical(docs)
        return cls(np.array([len(s.split()) for s in docs], "i"), vocab, raw, bank)

    def save(self, path):
        dst = dict(words=self.words)
        packed = orjson.dumps([list(d) for d in self.vocab])
        dst["tokens"] = np.frombuffer(zstd.ZstdCompressor(level=3).compress(packed), "u1")
        for k, m in self.saved.items():
            dst[k + "_data"] = m.data
            dst[k + "_indices"] = m.indices
            dst[k + "_ptr"] = m.indptr
        for k, a in self.bank.items():
            dst["d_" + k] = a
        np.savez(path, **dst)

    @classmethod
    def load(cls, path, method):
        bank = {}
        saved = {}
        with np.load(path) as a:
            tokens = orjson.loads(zstd.ZstdDecompressor().decompress(a["tokens"].tobytes()))
            vocab = [{t: i for i, t in enumerate(row)} for row in tokens]
            words = a["words"]
            for k in CHANNELS:
                p = a[k + "_ptr"]
                saved[k] = sparse.csr_matrix(
                    (a[k + "_data"], a[k + "_indices"], p), shape=(len(p) - 1, len(words))
                )
            for key in DENSE[method]:
                k = "bge" if key == "raw" else key
                if k not in bank:
                    bank[k] = a["d_" + k]
        return cls(words, vocab, saved, bank)

    def signals(self, qs, q, method):
        if not len(qs) or method not in METHODS:
            raise ValueError("Check query inputs")
        parts = list(zip(*(tokens(s) for s in qs), strict=True))
        a, b, c = [matrix(row, t, False) for row, t in zip(parts, self.vocab, strict=True)]
        binary = b.copy()
        binary.data[:] = 1
        log = b.copy()
        log.data = 1 + np.log(log.data)
        queries = (a, b, log, binary, binary, binary, c)
        out = {k: (r @ self.saved[k]).toarray() for k, r in zip(CHANNELS, queries, strict=True)}
        for key in DENSE[method]:
            z = self.bank["bge" if key == "raw" else key]
            if len(q[key]) != len(qs) or not np.isfinite(q[key]).all():
                raise ValueError("Check query encoding")
            # A fixed contraction order makes batching independent of the other queries.
            out[key] = np.einsum("nd,md->nm", q[key], z, optimize=False)
        return out

    def lookup(self, questions, q, method, size=SIZE, context=True):
        if not 1 <= size <= len(self.words):
            raise ValueError("Check local candidate count")
        raw = self.signals(questions, q, method)
        z = {k: standard(v) for k, v in raw.items()}
        strength = z["bm"] + z["stem"] + z["tfidf"] + 0.35 * z["pair"]
        focus = 4 * strength / 3
        if "sse" in z:
            focus = focus + 1.5 * z["sse"]
        if "bge" in z:
            focus = focus + 2 * z["bge"] + 1.5 * z["raw"]
        ids = order(focus, size)
        base = self.words[ids]
        x = [
            base,
            base / self.words.mean(),
            ids / len(self.words),
            np.broadcast_to([len(self.words)], ids.shape),
        ]
        names = ["length", "relative", "position", "passages"]
        for prefix, values in list(raw.items()) + [("blend", focus)]:
            v = z[prefix] if prefix in z else standard(values)
            val = take(values, ids)
            pos = np.array(
                [np.searchsorted(np.sort(-a), -c) for a, c in zip(values, val, strict=True)]
            )
            norm = take(v, ids)
            x.extend([val, norm, norm - v.max(1, keepdims=True), pos])
            names.extend(prefix + "_" + k for k in ("value", "scaled", "gap", "rank"))
        for k, signal in [("terms", strength), ("mix", focus)]:
            if k == "mix" and method == "terms":
                continue
            if context:
                for t in (1, 8, 64):
                    prev, nxt = neighborhood(signal, t)
                    one = take(prev, ids)
                    two = take(nxt, ids)
                    x.extend([one, two, one + two])
                    names.extend(f"{k}_{t}_{r}" for r in ("left", "right", "sum"))
        query_shape = np.array(
            [
                [
                    len(s.split()),
                    s.lower().count(" and "),
                    s.count(","),
                    sum(t[0].isupper() for t in s.split()[1:]),
                ]
                for s in questions
            ]
        )
        x.extend(np.broadcast_to(a[:, None], ids.shape) for a in query_shape.T)
        names.extend(["words", "and", "comma", "capitals"])
        return Proposal(ids, np.stack(x, -1).astype("f"), tuple(names))
