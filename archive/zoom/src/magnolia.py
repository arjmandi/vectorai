"""Frozen question likelihood inputs. No answer or reference is opened here."""

from dataclasses import dataclass

import numpy as np

from .guten import check

PROMPT = "Write a question that can be answered by the following passage: "
LAYERS = 8
HEADS = 6


@dataclass(frozen=True)
class Job:
    at: int
    left: int
    right: int
    ids: list
    question: list
    pos: np.ndarray
    word: np.ndarray
    spaces: int
    shared: int
    missing: int

    @classmethod
    def make(cls, shelf, at, a, b, q, encoding, start):
        ids = encoding.ids
        check(ids[: len(start)] == start and ids[-1] == q[-1] == 1 and len(ids) > len(start) + 1)
        check(max(max(ids), max(q)) < 32000 and not set((0, 1)).intersection(ids[:-1] + q[:-1]))
        pos = np.arange(len(start), len(ids) - 1)
        left, u = np.asarray(encoding.offsets)[pos].T + (shelf.begin[a] - len(PROMPT))
        check(
            (u >= left).all()
            and (u <= shelf.end[b - 1]).all()
            and (left >= shelf.begin[a] - 1).all()
        )
        first = shelf.end[a:b].searchsorted(left, side="right").clip(0, b - a - 1)
        last = shelf.begin[a:b].searchsorted(u, side="left")
        check((np.diff(first) >= 0).all())
        return cls(
            at,
            a,
            b,
            ids,
            q,
            pos,
            first,
            int((last <= first).sum()),
            int((last > first + 1).sum()),
            b - a - len(np.unique(first)),
        )

    def compact(self, z):
        if z.ndim != 2 or len(z) < len(self.ids):
            raise ValueError("Invalid features")
        ans = np.zeros((self.right - self.left, z.shape[1]), z.dtype)
        np.add.at(ans, self.word, z[self.pos])
        return ans


def inputs(shelf, questions, d, ids, t):
    start = t.encode(PROMPT.strip(), add_special_tokens=False).ids
    keep = np.take_along_axis(d["ids"], ids, axis=1).ravel()
    query = t.encode_batch(questions)
    check(len(query) == len(ids))
    text = t.encode_batch([PROMPT + shelf.local(k) for k in keep])
    jobs = [
        Job.make(shelf, i, shelf.lo[j], shelf.hi[j], query[i // ids.shape[1]].ids, e, start)
        for i, (j, e) in enumerate(zip(keep, text, strict=True))
    ]
    for k in ("lo", "hi"):
        pos = np.take_along_axis(d[k], ids, axis=1).ravel()
        check(np.array_equal(pos, [c.left if k == "lo" else c.right for c in jobs]))
    return jobs


def batch(jobs):
    m = max(len(z.ids) for z in jobs)
    n = max(len(z.question) for z in jobs)
    src = np.zeros((len(jobs), m), "i8")
    tgt = np.zeros((len(jobs), n), "i8")
    for j, c in enumerate(jobs):
        src[j, : len(c.ids)] = c.ids
        tgt[j, : len(c.question)] = c.question
    return src, tgt


def quadrature(n):
    check(n >= 1)
    t, w = np.polynomial.legendre.leggauss(n)
    return list(zip((1 + t) * 0.5, w * 0.5, strict=True))
