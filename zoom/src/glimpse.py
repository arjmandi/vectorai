"""An index of source counts and a handful of bounded moments per nonempty posting."""

from dataclasses import dataclass

import numpy as np
import orjson

from .landmarks import Dictionary, terms
from .portrait import ensure
from .surprise import Chosen, Recipe

OMEGA = np.pi * np.array([1.0, 2.0, 4.0, 8.0])
BASE = ("simple", "bm25", "tfidf", "id", "weight", "square", "rate", "lift", "stop")
PLACE = ("lead8", "lead24", *(f"{a}{h}" for h in (1, 2, 4, 8) for a in ("cos", "sin")))
WIDTH = len(BASE) + len(PLACE)
PRIOR = Recipe("positive", "lift", "log", 0.0, "energy")


def moments(d, texts):
    """Align the sparse chapter vocabulary against every token of the edition."""
    out = np.empty((len(d.keys), len(PLACE)), np.float32)
    lookup = np.full(len(d.index), -1, dtype=np.int32)
    for i, source in enumerate(texts):
        a, b = d.ptr[i : i + 2]
        term = np.fromiter((d.index[w] for w in terms(source)), dtype=np.int32)
        ensure(len(term) == d.length[i] and len(term) > 0)
        lookup[d.keys[a:b]] = np.arange(b - a)
        j = lookup[term]
        ensure(np.array_equal(d.keys[a:b][j], term))
        tf = np.bincount(j, minlength=b - a)
        ensure(np.array_equal(d.count[a:b], tf))
        s = (np.arange(len(term)) + 0.5) / len(term)
        vals = [np.exp(-8 * s), np.exp(-24 * s)]
        for f in OMEGA:
            vals.extend((np.cos(f * s), np.sin(f * s)))
        for k, col in enumerate(vals):
            out[a:b, k] = np.bincount(j, col) / tf
    return out


@dataclass
class Index:
    index: dict
    length: np.ndarray
    ptr: np.ndarray
    chapter: np.ndarray
    prior: np.ndarray
    data: np.ndarray

    @property
    def n(self):
        return len(self.length)

    @property
    def rows(self):
        return len(self.chapter)

    def verify(self):
        ensure(2 <= self.n <= 4096 and 0 < len(self.index) <= 10**7)
        ensure(self.rows == len(self.data) == len(self.prior) == self.ptr[-1])
        ensure(self.data.shape == (self.rows, WIDTH) and len(self.ptr) == len(self.index) + 1)
        ensure(self.prior.ndim == self.ptr.ndim == self.chapter.ndim == self.length.ndim == 1)
        ensure(self.ptr[0] == 0 and (np.diff(self.ptr) > 0).all() and (self.length > 0).all())
        ensure(
            list(self.index.values()) == list(range(len(self.index)))
            and all(type(k) is str and k for k in self.index)
        )
        ensure((self.chapter >= 0).all() and (self.chapter < self.n).all())
        breaks = np.zeros(self.rows, bool)
        breaks[self.ptr[:-1]] = True
        ensure(np.all(breaks[1:] | (np.diff(self.chapter) > 0)))
        ensure(
            np.isfinite(self.data).all()
            and np.isfinite(self.prior).all()
            and (self.prior > 0).all()
        )
        ensure(np.all(np.abs(self.data[:, len(BASE) :]) <= 1.0) and (self.data[:, :7] > 0).all())
        ensure(
            all(
                x.flags.c_contiguous
                for x in (self.length, self.ptr, self.chapter, self.prior, self.data)
            )
        )
        ensure(self.prior.dtype == np.dtype("<f8") and self.data.dtype == np.dtype("<f4"))
        ensure(all(x.dtype == np.dtype("<i4") for x in (self.length, self.ptr, self.chapter)))
        return self

    def save(self, path):
        self.verify()
        tmp = path.with_suffix(".stage")
        with tmp.open("wb") as stream:
            np.savez(
                stream,
                names=np.frombuffer(orjson.dumps(list(self.index)), dtype="u1"),
                length=self.length,
                ptr=self.ptr,
                chapter=self.chapter,
                prior=self.prior,
                data=self.data,
            )
        tmp.replace(path)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        names = orjson.loads(f["names"].tobytes())
        return Index(
            {v: i for i, v in enumerate(names)},
            f["length"],
            f["ptr"],
            f["chapter"],
            f["prior"],
            f["data"],
        ).verify()


def prepare(texts, estimate):
    d = Dictionary.build(texts)
    w = Chosen(d, estimate(d))
    prior, density, intercept, keep = w.linear(PRIOR, None)
    ensure(np.all(keep) and not density.any() and not intercept.any())
    n = w.n
    df = np.bincount(d.keys)
    u = 0.25 + w.idf
    a = w.weight("lift")
    ensure(np.array_equal(a, u * (1.0 + np.log(d.count))))
    mass = np.bincount(d.doc, a * a * (df[d.keys] / n))
    simple = a / np.sqrt(mass[d.doc])
    tfidf = w.weight("tfidf") / np.sqrt(np.bincount(d.doc, d.tfidf**2)[d.doc])
    rate = w.weight("poisson")
    lift = np.log((d.count / w.background + 200.0) / (d.length[d.doc] + 200.0))
    stop = d.features[:, 16] == 1
    base = np.column_stack([simple, d.bm, tfidf, u, a, u * u, rate, lift, stop]).astype("<f4")
    order = np.argsort(d.keys, kind="stable")
    values = np.concatenate((base, moments(d, texts)), axis=1)
    return Index(
        d.index,
        d.length.astype("<i4"),
        np.r_[0, np.cumsum(df)].astype("<i4"),
        d.doc[order].astype("<i4"),
        prior[order],
        np.ascontiguousarray(values[order]),
    ).verify()
