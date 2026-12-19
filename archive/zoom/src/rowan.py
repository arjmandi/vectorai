"""Reference-free routing diagnostics in original reader coordinates."""

from dataclasses import dataclass

import numpy as np

from .address_kernel import kernel

TEMP = 0.8
METHODS = ("random", "window", "answer", "attention", "effect", "plus_attention", "plus_effect")
LEVELS = (0.25, 0.5, 0.75)
SOFT = (0.02, 0.5, 8.0)
LIMIT = 30


def check(ok):
    if not ok:
        raise ValueError("Check passage support, charges or dimensions")


@dataclass(frozen=True)
class Input:
    ids: np.ndarray
    types: np.ndarray
    question: np.ndarray
    length: np.ndarray

    @classmethod
    def make(cls, pairs):
        qlen = np.array([len(q) for q, _ in pairs], int)
        dlen = np.minimum([len(d) for _, d in pairs], 381 - qlen)
        check(len(qlen) > 0 and qlen.min() > 0 and dlen.min() > 0)
        size = qlen + dlen + 3
        ids = np.zeros((len(size), 8 * ((int(size.max()) + 7) // 8)), dtype="i")
        group = np.zeros_like(ids)
        for k, (q, d) in enumerate(pairs):
            begin = qlen[k] + 2
            end = begin + dlen[k]
            ids[k, 0] = 101
            ids[k, 1 : begin - 1] = q
            ids[k, begin - 1] = 102
            ids[k, begin:end] = d[: dlen[k]]
            ids[k, end] = 102
            group[k, begin : end + 1] = 1
        check(np.all((ids != 0).sum(1) == size))
        return cls(ids, group, qlen, dlen)

    @property
    def begin(self):
        return self.question + 2

    @property
    def valid(self):
        return self.ids != 0

    @property
    def doc(self):
        v = np.arange(self.ids.shape[1])
        return (v >= self.begin[:, None]) & (v < (self.begin + self.length)[:, None])

    @property
    def bill(self):
        return self.begin + self.length + 1

    def choose(self, logits, keep=None, ranks=None):
        n, w = self.ids.shape
        y = np.ascontiguousarray(logits, dtype="f")
        check(y.shape == (n, w, 2) and np.isfinite(y).all() and np.abs(y).max() < 1000.0)
        rank = np.zeros(n, dtype="i") if ranks is None else np.asarray(ranks, dtype="i")
        if keep is not None:
            check(
                keep.dtype == bool
                and keep.shape == self.ids.shape
                and np.all((keep & self.doc).any(1))
            )
            y = np.where(keep[:, :, None] | ~self.doc[:, :, None], y, -5000.0).astype("f")
        parts = np.column_stack(
            (np.arange(n), self.begin, self.begin + self.length, rank, np.zeros(n, int))
        )
        return kernel().decode(y, parts.astype("i"), LIMIT)

    def surviving(self, keep, answer):
        a, b = answer[:, 1:3].astype(int).T
        check(np.all(a >= 0) and np.all(a < b) and np.all(b <= self.length))
        r = np.arange(len(a))
        return keep[r, self.begin + a] & keep[r, self.begin + b - 1]

    def rows(self, keep):
        live = (~self.doc & self.valid) | (keep & self.doc)
        check(keep.dtype == bool and keep.shape == live.shape and np.all((live & self.doc).any(1)))
        width = 8 * ((int(live.sum(1).max()) + 7) // 8)
        out = np.zeros((len(live), width), dtype="i")
        i, j = np.nonzero(live)
        slot = np.cumsum(live, axis=1)[i, j] - 1
        out[i, slot] = j
        return out, np.arange(width) < live.sum(1, keepdims=True)


def normalize(mass, visible):
    check(
        mass.shape == visible.shape
        and visible.dtype == bool
        and np.isfinite(mass).all()
        and np.all(mass >= 0)
        and np.all(visible.any(1))
    )
    x = np.where(visible, mass, 0.0)
    total = x.sum(1, keepdims=True)
    return np.divide(
        x,
        np.maximum(total, 1.0e-30),
        out=visible / visible.sum(1, keepdims=True),
        where=total > 1.0e-30,
    )


def response(logits, allowed):
    z = np.asarray(logits, dtype=float)
    check(
        z.shape == (*allowed.shape, 2)
        and allowed.dtype == bool
        and allowed.any(1).all()
        and np.isfinite(z).all()
    )
    s = np.where(allowed[:, :, None], z / TEMP, -np.inf)
    top = s.max(1, keepdims=True)
    p = np.exp(s - top)
    den = p.sum(1, keepdims=True)
    v = TEMP * (top + np.log(den))[:, 0] - 0.5 * z[:, 0]
    return v.sum(1), (p / den).mean(2)


def magnitude(g):
    return np.sqrt(np.square(g.sum(1)) + np.square(g).sum(1))


def channels(grad, attention, doc):
    g = np.asarray(grad, float)
    check(g.shape == (len(doc), 12, doc.shape[1]) and np.isfinite(g).all())
    out = [normalize(a, doc) for a in (magnitude(g), magnitude(g[:, 6:]), attention)]
    return np.stack(out, axis=-1)


def scores(pack, logits, channel, random):
    doc = pack.doc
    check(channel.shape == (*doc.shape, 3) and np.allclose(channel.sum(1), 1.0, atol=1.0e-5))
    effect, attention = channel[:, :, 0], channel[:, :, 2]
    endpoint = response(logits, doc)[1]
    answer = pack.choose(logits)
    middle = pack.begin + 0.5 * (answer[:, 1] + answer[:, 2] - 1)
    window = -np.abs(np.arange(doc.shape[1]) - middle[:, None])
    result = dict(
        random=random,
        window=window,
        answer=endpoint,
        attention=attention,
        effect=effect,
        plus_attention=0.55 * endpoint + 0.45 * attention,
        plus_effect=0.55 * endpoint + 0.45 * effect,
    )
    check(tuple(result) == METHODS)
    return result


def retain(score, doc, level):
    check(
        0.0 < level <= 1.0
        and score.shape == doc.shape
        and np.isfinite(score).all()
        and doc.dtype == bool
        and doc.any(1).all()
    )
    amount = np.ceil(level * doc.sum(1)).astype(int)
    order = np.argsort(np.where(doc, -score, np.inf), axis=1, kind="stable")
    keep = np.zeros_like(doc)
    np.put_along_axis(keep, order, np.arange(doc.shape[1]) < amount[:, None], axis=1)
    check(np.all(keep.sum(1) == amount) and not (keep & ~doc).any())
    return keep
