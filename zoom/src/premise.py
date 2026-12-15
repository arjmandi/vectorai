"""Search source windows for individual claims, preserving the original subword positions."""

import re
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix

SPLIT = re.compile(r"(?<=[。！？；])|(?<=[.!?;])(?:\s+|$)|\n+")
WIDTH = 144
MAX_LABEL = 84
STRIDE = 72


def matrix(tokens, owner, rows, index):
    subset = np.flatnonzero(np.isin(tokens, index))
    return csr_matrix(
        (np.ones(len(subset), "f"), (owner[subset], np.searchsorted(index, tokens[subset]))),
        shape=(rows, len(index)),
    )


def pairgram(x):
    return x[:-1].astype(np.int64) * 300000 + x[1:]


def search(chunks, candidates):
    """Compute one BM25 score per claim and source window with single tokens and bigrams."""
    out = np.zeros((len(candidates), len(chunks)), float)
    size = np.array(list(map(len, chunks)))
    length = np.array(list(map(len, candidates)))
    h = np.concatenate(chunks)
    g = np.concatenate(candidates)
    for gram, weight in [(1, 1.0), (2, 0.65)]:
        row = np.repeat(np.arange(len(size)), size)
        col = np.repeat(np.arange(len(length)), length)
        if gram == 2:
            ok = np.diff(row) == 0
            h = pairgram(h)[ok]
            row = row[:-1][ok]
            good = np.diff(col) == 0
            g = pairgram(g)[good]
            col = col[:-1][good]
        index = np.unique(g)
        docs = matrix(h, row, len(size), index)
        q = matrix(g, col, len(length), index)
        if not len(q.data) or not len(docs.data):
            continue
        df = np.bincount(docs.indices, minlength=len(index))
        inverse = np.log((len(size) + 1) / (df + 0.5))
        frac = 1.2 * (0.25 + 0.75 * size / size.mean())
        denom = docs.data + np.repeat(frac, np.diff(docs.indptr))
        docs.data = 2.2 * docs.data / denom * inverse[docs.indices]
        q.data[:] = 1.0
        out += weight * (q @ docs.T).toarray()
    return out


class Extract:
    def __init__(self, tokenizer):
        self.t = tokenizer
        self.t.no_truncation()
        self.t.no_padding()
        self.source = lru_cache(maxsize=6)(self._source)

    def _source(self, text):
        a = np.array(self.t.encode(text, add_special_tokens=False).ids, "i")
        if not len(a):
            raise ValueError("Missing source")
        starts = list(range(0, max(1, len(a) - WIDTH + 1), STRIDE))
        if starts[-1] + WIDTH < len(a):
            starts.append(len(a) - WIDTH)
        return a, np.array(starts), [a[i : i + WIDTH] for i in starts]

    def claims(self, text):
        parts = [s.strip() for s in SPLIT.split(text) if s.strip()]
        out = []
        for z in self.t.encode_batch(parts, add_special_tokens=False):
            tokens = z.ids
            for i in range(0, len(tokens), MAX_LABEL):
                piece = tokens[i : i + MAX_LABEL]
                if (
                    (len(piece) < 5 or (out and len(out[-1]) < 5))
                    and out
                    and len(piece) + len(out[-1]) <= MAX_LABEL
                ):
                    out[-1] += piece
                else:
                    out.append(piece)
        return [np.asarray(c, "i") for c in out] or [np.array([3], "i")]

    def pairs(self, source, summary):
        x, positions, windows = self.source(source)
        q = self.claims(summary)
        cost = search(windows, q)
        for text, score in zip(q, cost, strict=True):
            i = int(score.argmax())
            ok = np.flatnonzero(np.abs(positions - positions[i]) >= WIDTH)
            used = len(ok) > 0
            if not used:
                ok = np.flatnonzero(positions != positions[i])
            ids = [i]
            if len(ok):
                ids.append(int(ok[score[ok].argmax()]))
            for rank, k in enumerate(ids):
                tokens = np.concatenate(([1], windows[k], [2], text, [2])).astype("i")
                yield (
                    tokens,
                    (
                        rank,
                        len(x),
                        int(positions[k]),
                        len(windows[k]),
                        len(text),
                        score[k],
                        score[k] / len(text),
                        int(rank == 0 or used),
                    ),
                )
