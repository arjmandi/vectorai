"""Separate full article encoding, sparse archival of requested outputs and answering."""

from dataclasses import dataclass

import numpy as np

from .fact_codec import RELATIONS, Coordinates, encode
from .fact_spans import evaluate
from .two_roles import source_key

AXES = ("ids", "shape", "line", "left", "right")


@dataclass(frozen=True)
class Archive:
    names: tuple
    ptr: np.ndarray
    roles: np.ndarray
    marks: np.ndarray
    data: Coordinates

    @classmethod
    def from_sources(cls, rows, limit=512, tok=None):
        names = []
        bounds = [0]
        record = [0]
        channels = []
        docs = []
        for h, t, lines, requested in rows:
            if source_key(t, lines) != h:
                raise ValueError("Check content identity")
            doc = encode(t, lines, limit, tok)
            roles = sorted(set(requested))
            if not roles or not (0 <= roles[0] <= roles[-1] < len(RELATIONS)):
                raise ValueError("Unknown channel")
            docs.append(doc)
            names.append(h)
            channels.extend(roles)
            bounds.append(bounds[-1] + len(doc.ids))
            record.append(record[-1] + len(roles))
        if not docs or len(set(names)) != len(names):
            raise ValueError("Expected distinct sources")
        data = Coordinates(*(np.concatenate([getattr(d, k) for d in docs]) for k in AXES))
        return cls(tuple(names), np.array(bounds), np.array(channels, "u1"), np.array(record), data)

    def store(self, path):
        np.savez_compressed(
            path,
            names=np.array(self.names, "S64"),
            ptr=self.ptr,
            marks=self.marks,
            roles=self.roles,
            **self.data.__dict__,
        )

    @classmethod
    def open(cls, path):
        with np.load(path) as f:
            names = tuple(h.decode("ascii") for h in f["names"])
            return cls(names, f["ptr"], f["roles"], f["marks"], Coordinates(*(f[k] for k in AXES)))

    def one(self, i):
        if not 0 <= i < len(self.names):
            raise IndexError("Check article index")
        view = slice(*self.ptr[i : i + 2])
        return Coordinates(*(getattr(self.data, k)[view] for k in AXES))

    def batches(self, capacity=4096, max_size=96):
        if capacity <= 0 or max_size <= 0:
            raise ValueError("Check writer capacity")
        length = np.diff(self.ptr)
        items = np.argsort(-length, kind="stable")
        j = 0
        while j < len(items):
            n = min(max_size, max(1, capacity // int(length[items[j]])))
            yield items[j : j + n]
            j += n

    def tensors(self, group):
        n = self.ptr[group + 1] - self.ptr[group]
        cols = np.arange(n.max())
        idx = self.ptr[group, None] + cols
        pad = cols >= n[:, None]
        idx[pad] = 0
        x, y = self.data.ids[idx], self.data.shape[idx]
        x[pad], y[pad] = 0, 0
        return x, y

    def targets(self, i):
        return self.roles[slice(*self.marks[i : i + 2])]

    def offsets(self):
        return np.r_[0, np.cumsum(np.repeat(np.diff(self.ptr), np.diff(self.marks)))]


class Slice:
    """The model always emits all roles. The test cache keeps slices used by at least one route."""

    def __init__(self, corpus, scores):
        self.corpus = corpus
        self.scores = scores
        self.index = {k: i for i, k in enumerate(corpus.names)}
        self.ptr = corpus.offsets()
        if scores.shape != (self.ptr[-1], 2) or not np.isfinite(scores).all():
            raise ValueError("Incomplete article field")

    def get(self, h, role):
        i = self.index[h]
        k = self.corpus.marks[i] + self.corpus.targets(i).tolist().index(RELATIONS.index(role))
        return self.corpus.one(i), self.scores[slice(*self.ptr[k : k + 2])]

    def read(self, h, role, count, width=30, temperature=1.0):
        c, v = self.get(h, role)
        return c, evaluate(v, c.line, count, width, temperature)

    @classmethod
    def write(cls, corpus, predict, capacity=4096, progress=None, all_channels=False):
        if all_channels:
            k = len(RELATIONS)
            n = len(corpus.names)
            corpus = Archive(
                corpus.names,
                corpus.ptr,
                np.tile(np.arange(k, dtype="u1"), n),
                np.arange(n + 1) * k,
                corpus.data,
            )
        ptr = corpus.offsets()
        scores = np.full((ptr[-1], 2), np.nan, "f")
        for b, group in enumerate(corpus.batches(capacity)):
            ids, shape = corpus.tensors(group)
            out = predict(ids, shape)
            if out.shape != (*ids.shape, len(RELATIONS), 2):
                raise ValueError("Writer must predict every channel")
            for j, i in enumerate(group):
                n = corpus.ptr[i + 1] - corpus.ptr[i]
                lo, hi = corpus.marks[i : i + 2]
                piece = out[j, :n, corpus.targets(i), :]
                scores[ptr[lo] : ptr[hi]] = piece.reshape(-1, 2)
            if progress is not None:
                progress(b, ids.size)
        return cls(corpus, scores)
