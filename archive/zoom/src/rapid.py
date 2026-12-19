"""Independent book search. Score word matches from raw IDs at a chosen depth."""

from dataclasses import dataclass

import numpy as np

from .index import BM
from .last_live import Full, best, query
from .native import extension
from .role_features import summarize
from .vertex_support import checked_ptr

ENCODERS = ("static", "vector", "faces", "original")
LAYERS = {"mean": 1, "local": 34, "relative": 70}
LEX = 36
MAX = 256
NOMINAL = 128
LOOKS = (16, 32, 64, 128, 256)


class Book:
    """One source, no observed questions or scores."""

    def __init__(self, docs, codes, ptr, skip):
        self.raw = docs
        self.links = BM(docs)
        self.ptr = checked_ptr(ptr, len(codes), 3).astype("i")
        if len(docs) + 1 != len(ptr) or len(docs) < MAX:
            raise ValueError("Check shortlist capacity")
        self.lex = extension("rapid").Lex(codes, self.ptr, np.asarray(sorted(skip), "<u2"))
        self.length = np.diff(self.ptr).astype("i")
        self.words = np.array([len(x.split()) for x in docs], dtype="f")

    def proposals(self, s, count):
        if count not in LOOKS:
            raise ValueError("Invalid proposal depth")
        score = self.links.single(s)
        ids = best(score, count).astype("i", copy=False)
        return ids, score[ids]

    def features(self, token, ids, score):
        n = len(ids)
        if (
            ids.shape != (n,)
            or ids.dtype != np.int32
            or not 1 <= n <= MAX
            or score.shape != (n,)
            or not np.isfinite(score).all()
        ):
            raise ValueError("Invalid contenders")
        matches = self.lex.read(token, ids)
        extra = np.empty((n, LEX), dtype="f")
        extra[:, :28] = matches
        extra[:, 28] = self.words[ids]
        extra[:, 29] = self.links.length[ids]
        extra[:, 30] = self.length[ids] / np.maximum(1, extra[:, 29])
        extra[:, 31] = score
        extra[:, 32] = score - score[0]
        extra[:, 33] = score / max(0.01, score[0])
        extra[:, 34] = np.arange(n)
        extra[:, 35] = np.minimum(ids, len(self.raw) - ids - 1) / len(self.raw)
        return extra

    def bytes(self):
        matrix = self.links.matrix
        return (
            sum(
                a.nbytes
                for a in (
                    matrix.data,
                    matrix.indices,
                    matrix.indptr,
                    self.words,
                    self.length,
                    self.ptr,
                    self.links.length,
                )
            )
            + self.lex.bytes()
        )


def price(features, layer, extra=None):
    if features.ndim != 2 or features.shape[1] != LEX or not np.isfinite(features).all():
        raise ValueError("Check features")
    if layer == "lex":
        return features
    if layer not in LAYERS or extra is None or extra.ndim != 2 or extra.shape[0] != len(features):
        raise ValueError("Check layer")
    count = LAYERS[layer]
    if extra.shape[1] < count:
        raise ValueError("Missing contextual signals")
    return np.ascontiguousarray(np.hstack((features, extra[:, :count])), dtype="f")


class Prepared:
    def __init__(self, doc, ptr):
        self.record = Full(doc, ptr)
        self.kernel = extension("role")

    def scores(self, q, ids):
        return self.record.prepare(query(q)).read(ids)

    def field(self, q, ids, token):
        if len(ids) > MAX:
            raise ValueError("Unexpected depth")
        ref = self.record
        x, idx = ref.ops.gather(ref.doc, ref.ptr, ids)
        z = query(q) @ x.T
        return summarize(token, self.kernel.measure(z, idx)).layer("relative")


def coefficient(model, a):
    return model.predict(a, thread_count=1, prediction_type="RawFormulaVal")


def ranking(ids, score, k=8):
    return ids[np.lexsort((ids, -score))[:k]]


def by_positions(lengths, budget):
    """The largest complete prefix that fits, subject to one valid list."""
    if len(lengths) < 8 or lengths.ndim != 1 or lengths.min() < 3 or budget < 1:
        raise ValueError("Check lengths")
    return max(8, int(np.searchsorted(np.cumsum(lengths), budget, side="right")))


def mass_limit(logits, keep):
    """Buy the shortest prefix covering a specified fraction of posterior mass."""
    if logits.ndim != 1 or len(logits) < 8 or not np.isfinite(logits).all() or not 0 < keep <= 1:
        raise ValueError("Invalid mass limit")
    p = 1.0 / (1.0 + np.exp(-np.clip(logits, -32.0, 32.0)))
    s = np.cumsum(p)
    return max(8, 1 + int(np.searchsorted(s, keep * s[-1], side="left")))


@dataclass(frozen=True)
class Plan:
    rule: str
    depth: int
    mode: str
    layer: str
    parameter: float = 0

    def __post_init__(self):
        if self.depth not in LOOKS or self.mode not in (*ENCODERS, "bm", "lex"):
            raise ValueError("Invalid index")
        if self.rule not in ("fixed", "positions", "mass", "prior"):
            raise ValueError("Invalid selection")
        if self.mode in ("bm", "lex"):
            if self.layer != self.mode or self.rule != "fixed":
                raise ValueError("Invalid lexical alternative")
        elif self.layer not in ("plain", *LAYERS):
            raise ValueError("Invalid ordering")
        if self.rule == "positions" and (
            int(self.parameter) != self.parameter or self.parameter < 1
        ):
            raise ValueError("Check position budget")
        if self.rule == "prior" and not (
            8 <= self.parameter <= self.depth and self.parameter == int(self.parameter)
        ):
            raise ValueError("Check prior depth")
        if self.rule == "mass" and not 0 < self.parameter <= 1:
            raise ValueError("Check required mass")

    @property
    def name(self):
        return f"{self.mode}_{self.layer}_{self.depth}_{self.rule}_{self.parameter:g}"


def purchase(plan, lengths, base, lexical):
    n = plan.depth
    if lengths.shape != (n,):
        raise ValueError("Incorrect number of candidates")
    if plan.rule == "fixed":
        return slice(None)
    if plan.rule == "positions":
        return slice(by_positions(lengths, int(plan.parameter)))
    x = coefficient(lexical, base)
    perm = np.argsort(-x, kind="stable")
    if plan.rule == "mass":
        return perm[: mass_limit(x[perm], plan.parameter)]
    return perm[: int(plan.parameter)]
