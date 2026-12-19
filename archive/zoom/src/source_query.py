"""Compute and rank document probes from a local table of textual terms."""

import numpy as np

from .book_heat import Heat
from .library_search import order, standard, take
from .quick_book import Compact
from .source_terms import apply, queries

BASE = ("static_flat", "static")
VARIANTS = ("one", "short", "long", "combined", "heat")
KINDS = (*BASE, "diffuse", *(f"{key}_{z}" for key in ("bge", "sse") for z in VARIANTS), "transfer")
LEARN = tuple(k for k in KINDS if k not in BASE and k != "transfer")
POINTS = {"one": (1,), "short": (8,), "long": (32,), "combined": (1, 8, 32), "heat": (32,)}


def selected(method):
    if method not in KINDS:
        raise ValueError(method)
    if method in BASE or method == "diffuse":
        return "sse", ()
    if method == "transfer":
        return "bge", (32,)
    key, view = method.split("_")
    return key, POINTS[view]


def weights(row):
    return row / np.maximum(np.linalg.norm(row, axis=1, keepdims=True), 1.0e-12)


class Terms(Compact):
    def __init__(self, source, maps, heats):
        super().__init__(source)
        self.maps = maps
        self.heats = heats

    def request(self, questions, q, fast=False):
        return Inputs(self, questions, q, fast)


def heat_dict(source):
    h = Heat.from_rows(source)
    return np.stack([(h.modes * np.exp(-h.rates * t)) @ h.modes.T for t in (16.0, 256.0)]).astype(
        "f"
    )


class Inputs:
    def __init__(self, b, qs, q, fast):
        self.b = b
        self.fast = fast
        self.qs = qs
        self.q = q
        self.raw = b.signals(qs, {"sse": q}, "static", fast)
        self.z = {k: standard(v) for k, v in self.raw.items()}
        self.terms = self.z["bm"] + self.z["stem"] + self.z["tfidf"] + 0.35 * self.z["pair"]
        self.basic = 4 * self.terms / 3 + 1.5 * self.z["sse"]
        self.desc = np.array(
            [
                [
                    len(s.split()),
                    s.lower().count(" and "),
                    s.count(","),
                    sum(t[0].isupper() for t in s.split()[1:]),
                ]
                for s in qs
            ],
            "f",
        )
        self.vocab = None
        self.cached = {}
        self.signal = {}

    def multiply(self, x, y):
        return x @ y.T if self.fast else np.einsum("nd,md->nm", x, y, optimize=False)

    def latents(self, key, step):
        if not step:
            return self.q
        code = (key, step)
        if code not in self.cached:
            if self.vocab is None:
                self.vocab = queries(self.b.book, self.qs)
            self.cached[code] = weights(apply(self.vocab, self.b.maps[code]))
        return self.cached[code]

    def channel(self, key, step, band=0):
        name = (key, step, band)
        if name not in self.signal:
            v = self.latents(key, step)
            if band:
                v = self.multiply(v, self.b.heats[key][band - 1])
            z = self.multiply(v, self.b.book.bank[key])
            self.signal[name] = (z, standard(z))
        return self.signal[name]

    def features(self, method):
        key, d = selected(method)
        raw = list(self.raw.values())
        norm = list(self.z.values())
        extra = []
        base = self.basic
        if method == "transfer":
            extra = [self.channel(key, 32)] * 2
            focus = base + 2 * extra[0][1] + 1.5 * extra[1][1]
        elif method in BASE:
            focus = base
        elif method == "diffuse":
            extra = [self.channel(key, 0, b) for b in (1, 2)]
            focus = base + extra[0][1] + extra[1][1]
        else:
            extra = [self.channel(key, k) for k in d]
            if method.endswith("_heat"):
                extra.extend(self.channel(key, 32, b) for b in (1, 2))
            focus = base + (2.0 / len(extra)) * sum(z[1] for z in extra)
        ids = order(focus, 512).astype("i")
        raw.extend([v[0] for v in extra] + [focus])
        norm.extend([v[1] for v in extra] + [standard(focus)])
        ctx = [] if method == "static_flat" else [self.terms, focus]
        x = self.b.build(ids, self.b.book.words, self.desc, raw, norm, ctx, self.b.decay)
        return ids, x.T

    def scores(self, method, model, origin):
        ids, x = self.features(method)
        y = model.predict(x, prediction_type="RawFormulaVal", thread_count=2).reshape(ids.shape)
        seq = order(y, 32)
        return (take(ids, seq).astype("i") + origin, take(y, seq))
