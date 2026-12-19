"""CPU service for the all-price field. No question list, answers or stored scores."""

from dataclasses import dataclass

import numpy as np
import orjson
from sklearn.feature_extraction.text import TfidfVectorizer

from .guide_rank import block, channel, contrast, describe, guides, standard
from .index import BM
from .landmarks import Dictionary
from .native import extension
from .price_path import Path, quantize, winners
from .price_rounds import execute
from .whole_rank import box, calc, intercept


def signed(x):
    """Rowwise symmetric quantization. One positive scale per token."""
    x = np.asarray(x, dtype="f")
    if x.ndim != 2 or min(x.shape) < 1 or x.shape[1] > 1024 or not np.isfinite(x).all():
        raise ValueError("Check token matrix")
    if np.max(np.abs(x)) > 2:
        raise ValueError("Expected bounded coordinates")
    scales = np.maximum(1e-12, np.abs(x).max(axis=1) / np.float32(127))
    return np.ascontiguousarray(np.rint(x / scales[:, None]).astype("i1")), scales


@dataclass
class Store:
    tokens: np.ndarray
    scale: np.ndarray
    ptr: np.ndarray

    @classmethod
    def from_rows(cls, rows):
        pieces = []
        scales = []
        offsets = [0]
        for batch in rows:
            length = [len(v) for v in batch]
            if not length or min(length) <= 0:
                raise ValueError("Empty document")
            offsets.extend((offsets[-1] + np.cumsum(length)).tolist())
            doc, ds = signed(np.vstack(batch))
            pieces.append(doc)
            scales.append(ds)
        return cls(np.vstack(pieces), np.concatenate(scales), np.asarray(offsets, "i8"))

    def read(self, question, ids):
        q, qs = question
        rows = np.ascontiguousarray(ids, "i8")
        v = extension("demand").response(q, qs, self.tokens, self.scale, self.ptr, rows)
        return v.astype("f2").astype("f")


class Lexicon:
    """Prepare only the used sparse operators. Keep them in term-major order."""

    def __init__(self, docs):
        d = Dictionary.build(docs)
        self.index = d.index
        self.idf = 1 + np.log((len(docs) + 1) / (1 + np.bincount(d.keys)))
        keys = d.records(d.tfidf)
        self.length = np.sqrt(np.maximum(np.asarray(keys.power(2).sum(1)).reshape(1, -1), 1e-12))
        self.operators = {
            "tfidf": keys.T.tocsr(),
            "stem": d.records(d.bm).T.tocsr(),
            "count": d.records(np.ones(len(d.keys))).T.tocsr(),
            "summed": d.records(d.inverse[d.keys]).T.tocsr(),
            "rare": d.records(d.inverse[d.keys] ** 2).T.tocsr(),
        }
        self.grams = {}
        for name, analyzer, ngram in (
            ("characters", "char_wb", (3, 5)),
            ("bigrams", "word", (2, 2)),
        ):
            vec = TfidfVectorizer(
                analyzer=analyzer, ngram_range=ngram, sublinear_tf=True, dtype=np.float32
            )
            mat = vec.fit_transform(docs)
            self.grams[name] = (vec, mat.T.tocsr())

    def signals(self, texts):
        # Only the vocabulary is required by Dictionary.queries.
        raw = Dictionary.queries(self, texts)
        binary = raw.copy()
        binary.data[:] = 1
        cos = raw.copy()
        cos.data = (1 + np.log(cos.data)) * self.idf[cos.indices]
        norm = np.sqrt(np.maximum(np.asarray(cos.power(2).sum(1)), 1e-12))
        out = {}
        for k, mat in self.operators.items():
            vals = cos if k == "tfidf" else raw if k == "stem" else binary
            z = (vals @ mat).toarray()
            if k == "tfidf":
                z = z / self.length / norm
            out[k] = z.astype("f")
        for k, (vec, mat) in self.grams.items():
            out[k] = (vec.transform(texts) @ mat).toarray().astype("f")
        return out


class Text:
    def __init__(self, docs, offsets):
        if len(docs) < 32 or len(docs) != len(offsets):
            raise ValueError("Check passage inventory")
        self.docs = list(docs)
        self.offsets = list(offsets)
        self.sizes = np.array([len(p.split()) for p in docs])
        self.costs = quantize(np.log(self.sizes))
        self.bm = BM(docs)

    def format(self, ids):
        return orjson.dumps([(int(i), self.offsets[i], self.docs[i]) for i in ids])


def design(size, question, signals):
    x = block(signals)
    features = np.empty((1, len(size), 4), "f")
    features[..., 0] = size
    features[..., 1] = size / size.mean()
    features[..., 2:] = [len(question.split()), question.lower().count(" and ")]
    return np.concatenate([features, x], axis=2)[0]


def precise(a, cost, k, ids=None):
    if ids is None:
        ids = np.arange(len(a))
    idx = winners(a, cost[ids], k)
    return Path(ids[idx], a[idx], cost[ids[idx]], k, 0)


@dataclass
class Result:
    plan: Path
    direct: bytes
    paid: int
    rounds: int
    tokens: int


POLICIES = {
    "minimum": ("none", 0),
    "refund": ("refund", 25),
    "fixed": ("fixed", 64),
    "wide": ("fixed", 256),
}
METHODS = ("bm", "base", "mixed", "prefix", "pop", "all", *POLICIES)
PARTS = {
    method: (
        ("text",)
        if method == "bm"
        else ("text", "sparse", "dense")
        if method == "base"
        else ("text", "sparse", "dense", "late")
    )
    for method in METHODS
}


class Reader:
    def __init__(self, parts, models, project_query, encode_query, cap=1):
        self.text = parts["text"]
        self.cost = self.text.costs
        self.lex = parts.get("sparse")
        self.dense = parts.get("dense")
        self.store = parts.get("late")
        self.models = models
        self.bge = project_query
        self.encode = encode_query
        self.cap = cap

    def request(self, question, how, k=8):
        if how not in METHODS or not 1 <= k <= min(len(self.cost), 96):
            raise ValueError("Invalid request")
        bm = self.text.bm.score([question])
        cost = self.cost
        n = len(cost)
        paid = np.zeros(n, bool)
        batches = []

        def result(plan):
            rows = plan.open()[0]
            tokens = int(fees[paid].sum()) if batches else 0
            return Result(plan, self.text.format(rows), int(paid.sum()), len(batches), tokens)

        if how == "bm":
            return result(precise(quantize(np.log1p(bm[0])), cost, k))
        signals = self.lex.signals([question])
        dense, raw = self.bge(question) @ self.dense.T
        signals.update(bm=bm, dense=dense[None], raw=raw[None])
        cheap = design(self.text.sizes, question, signals)
        if how != "mixed":
            base = calc(self.models[0], cheap)
            forecast = intercept(base)
            if how == "base":
                return result(precise(forecast, cost, k))

        q = signed(self.encode(question))
        fees = np.diff(self.store.ptr)

        def fetch(ids):
            if paid[ids].any():
                raise RuntimeError("Re-read a paid response")
            paid[ids] = True
            batches.append(len(ids))
            return self.store.read(q, ids)

        def scores(ids, values, fields):
            z = describe(cheap[ids], contrast(values[None], fields)[0])
            return intercept(calc(self.models[1], z))

        if how == "mixed":
            v = fetch(np.arange(n))
            value = cheap[:, -4] + 3 * standard(v.sum(1)[None])[0]
            return result(precise(quantize(value), cost, k))

        guide = guides(cheap[None, :, -4], self.text.sizes)[0]
        if how in ("pop", "all", "prefix"):
            if how == "prefix":
                subset = np.sort(np.argsort(-forecast, kind="stable")[:96])
                indices = np.union1d(subset, guide)
            else:
                indices = subset = np.arange(n)
            v = fetch(indices)
            g = v[np.searchsorted(indices, guide)]
            stats = channel(g[None, :12], g[None, 12:])
            got = scores(subset, v[np.searchsorted(indices, subset)], stats)
            if how == "all":
                got = np.clip(got, *box(base, self.cap))
            return result(precise(got, cost, k, subset))

        lo, hi = box(base, self.cap)
        g = fetch(guide)
        stats = channel(g[None, :12], g[None, 12:])
        certified = np.clip(scores(guide, g, stats), lo[guide], hi[guide])
        lo[guide] = hi[guide] = certified

        def reveal(ids):
            return np.clip(scores(ids, fetch(ids), stats), lo[ids], hi[ids])

        schedule = execute(lo, hi, cost, k, paid, fees, forecast, reveal, *POLICIES[how])
        if not np.array_equal(schedule.paid, paid) or schedule.batches != tuple(batches):
            raise AssertionError("Mismatched bill")
        return result(schedule.plan)
