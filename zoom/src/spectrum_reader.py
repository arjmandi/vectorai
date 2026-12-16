"""Sparse nominations, positional credit and independent spectral observations."""

from dataclasses import dataclass
from time import perf_counter as clock

import numpy as np

from .coincidence import columns, positional
from .coincident_text import Words, expanded
from .corroborate import stem
from .index import terms
from .library_search import CHANNELS, MiniBook
from .native import extension
from .river_service import counted
from .spectrum import FLOOR, Spectrum
from .static_tables import normalize

DEPTH = 128
CUT = 8
PLAIN = ("word", "close")
CHEAP = "sparse"
TARGET = "scale"
FAMILIES = (*PLAIN, CHEAP, "pairs", "sse", "raw", "heat", TARGET, "slope")
POSITION = ("close", "pairs", "sse", "raw", TARGET, "slope")
DENSE = ("sse", "raw", "heat", TARGET, "slope")
PAIRS = columns("pairs")
ZERO = np.zeros(0, "i"), np.zeros(0, "f")


def postings(a):
    if not a.has_canonical_format:
        raise ValueError("Unsorted or duplicate postings")
    return tuple(
        np.ascontiguousarray(v, k)
        for v, k in zip((a.indptr, a.indices, a.data), ("i", "i", "f"), strict=True)
    )


def gloss(table, s):
    ids, counts = counted(table, s)
    return ids, np.sqrt(counts) * table.query[ids]


def dense(table, s):
    ids, counts = counted(table, s)
    x = (counts[:, None] * table.weights[ids]).sum(0, keepdims=True)
    x /= max(1.0, float(counts.sum()))
    raw = table.layers
    x = raw["dyt.beta"] * np.tanh(x * raw["dyt.alpha"] + raw["dyt.bias"])
    return normalize(x)[0]


def coded(text, vocab):
    seq = terms(text)
    v = [stem(t) if len(t) > 1 else None for t in seq]
    clean = [t for t in v if t is not None]
    pairs = [a + " " + b for a, b in zip(clean, clean[1:], strict=False)]
    row = text.split()
    question = np.array(
        (
            len(row),
            text.lower().count(" and "),
            text.count(","),
            sum(t[0].isupper() for t in row[1:]),
        ),
        "f",
    )
    words, stems, bigrams = (
        np.array([idx.get(w, -1) for w in col], "i")
        for idx, col in zip(vocab, (seq, v, pairs), strict=True)
    )
    return words, stems, bigrams, question


def compile_postings(base, extra=None):
    rows = [postings(base.saved[k]) for k in CHANNELS]
    if extra is not None:
        rows.append(postings(extra))
    return extension("spectrum").Nominations(base.words, rows)


@dataclass
class Panel:
    ids: np.ndarray
    sparse: np.ndarray
    stems: np.ndarray
    pos: object

    def pairs(self, selected):
        idx = np.ascontiguousarray(selected.reshape(1, -1), "i")
        ptr = np.array([0, len(self.stems)], "i")
        return self.pos.read(ptr, self.stems, idx, 2)[PAIRS]


def make_matrix(kind, sparse, pairs=None, vector=None, heat=None):
    """Same feature order in the fit, independent service and audit."""
    if kind not in FAMILIES:
        raise ValueError(kind)
    rows = [sparse]
    if kind in POSITION:
        rows.append(pairs)
    if kind == "sse":
        rows.append(vector)
    elif kind in DENSE:
        rows.append(heat[: 9 if kind == "slope" else 3 if kind == "raw" else 6])
    if len(rows) == 1:
        return np.ascontiguousarray(sparse, "f")
    return np.vstack(rows, dtype="f")


def top(ids, values, n=CUT):
    return ids[np.lexsort((ids, -values))[:n]]


def scalar(table, q, ids):
    return extension("spectrum").observe(table, np.ascontiguousarray(ids, "i"), q[None].astype("d"))


def exact_scan(book, query, ids):
    """All row values and scales, with no use of global population moments."""
    if query.ndim != 1:
        raise ValueError("Check query")
    c = book.filters[:3] * book.projection(query)
    y = c @ book.book.T
    z = (y - y.mean(1, keepdims=True)) / np.maximum(FLOOR, y.std(1, keepdims=True))
    return np.vstack((y[:, ids], z[:, ids]))


@dataclass
class Book:
    vocab: list
    plain: object
    full: object
    pos: object
    vectors: np.ndarray
    field: Spectrum
    tables: dict

    @classmethod
    def write(cls, docs, tables):
        t = [clock()]
        base = MiniBook.build(docs, {})
        lexical = sum(len(k.encode()) + 4 for idx in base.vocab for k in idx)
        t.append(clock())
        plain = compile_postings(base)
        t.append(clock())
        expanded_book = expanded(tables["shimmer"], docs)
        full = compile_postings(base, expanded_book)
        t.append(clock())
        w = Words.compile(base, docs)
        pos = positional(w)
        t.append(clock())
        d = np.ascontiguousarray(tables["sse"].encode(docs), "f")
        t.append(clock())
        r = Spectrum.write(d)
        t.append(clock())
        build = dict(
            zip(
                ("terms", "plain", "expanded", "positions", "sse", "solve"), np.diff(t), strict=True
            )
        )
        build.update(
            plain_bytes=plain.bytes + lexical,
            expanded_bytes=full.bytes + lexical,
            position_bytes=w.ptr.nbytes + w.idx.nbytes + w.weights.nbytes,
            position_active=(np.diff(w.ptr).max() + 1) * 3 * 8,
            sse_bytes=d.nbytes,
            field_bytes=r.bytes,
            text_bytes=sum(len(s.encode()) + 4 for s in docs),
            paragraphs=len(docs),
        )
        return cls(base.vocab, plain, full, pos, d, r, tables), build

    def request(self, text, plain=False):
        a, b, c, q = coded(text, self.vocab)
        index, e = (self.plain, ZERO) if plain else (self.full, gloss(self.tables["shimmer"], text))
        ids, x = index.rank(a, b, c, *e, q)
        return Panel(ids, x, b, self.pos)

    def inputs(self, s):
        """Columns on all nominations, for fitting and development verification."""
        q = dense(self.tables["sse"], s)
        out = {}
        for plain in (True, False):
            p = self.request(s, plain)
            y = p.pairs(p.ids)
            a = b = None
            if not plain:
                a = scalar(self.vectors, q, p.ids)
                b = self.field.ask(q).read(p.ids)
            for k in FAMILIES:
                if plain == (k in PLAIN):
                    out[k] = (p.ids, make_matrix(k, p.sparse, y, a, b))
        return out

    def design(self, kind, s, p, keys, prepared=None):
        """Read a paid subset. No other rich feature is computed."""
        x = p.sparse if keys is None else p.sparse[:, keys]
        if kind in ("word", CHEAP):
            return make_matrix(kind, x)
        ids = p.ids if keys is None else p.ids[keys]
        y = p.pairs(ids) if kind in POSITION or kind == "scan" else None
        a = b = None
        if kind in DENSE or kind == "scan":
            if prepared is None:
                q = dense(self.tables["sse"], s)
                if kind == "sse":
                    a = scalar(self.vectors, q, ids)
                elif kind == "scan":
                    b = exact_scan(self.field, q, ids)
                    kind = TARGET
                else:
                    prepared = self.field.ask(q, kind == "slope", kind != "raw")
            if prepared is not None:
                b = prepared.read(ids, kind == "slope", kind != "raw")
        return make_matrix(kind, x, y, a, b)
