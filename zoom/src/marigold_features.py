"""Features available before the answer is known. Each query owns a fresh vocabulary."""

from collections import Counter
from dataclasses import dataclass
from itertools import chain

import numpy as np

from .guten import check
from .marigold import COPIES, SCALES, carry, direct, smooth

ORDERS = ("who", "what", "how", "where", "when", "why", "which")
KEYS = (
    "reply_modern",
    "reply_margin",
    "reply_cross",
    "reply_raw",
    "local_mix",
    "local_bm25",
    "local_dense",
    "wide_bm25max",
    "wide_densemax",
    "wide_field",
)


@dataclass
class Source:
    words: list
    counts: Counter
    raw: list

    @classmethod
    def make(cls, shelf, normalize):
        raw = [s for c in shelf.chunks for s in c.split()]
        words = [tuple(normalize(v)) for v in raw]
        counts = Counter(chain.from_iterable(words))
        check(
            len(words) == shelf.n
            and counts == Counter(w for t in shelf.chunks for w in normalize(t))
        )
        return cls(words, counts, raw)


@dataclass
class Types:
    terms: list
    ranks: np.ndarray
    query: set
    x: np.ndarray
    cuts: tuple
    names: tuple

    def audit(self):
        check((self.ranks == 1).sum() == len(set(self.terms)))
        check(
            len(self.names) == len(set(self.names)) == self.cuts[-1]
            and np.all(np.diff(self.cuts) > 0)
        )
        check(self.x.shape == (len(self.terms), len(self.names)) and np.isfinite(self.x).all())
        check((self.ranks <= COPIES).all() and (self.ranks >= 1).all())
        return self


def word_signals(q, candidates, curves):
    """Align the eight observed traces to the words of their 32 original proposals."""
    _, d, z, v, slot, _, _, _, word, ll = candidates
    size = d["hi"][q] - d["lo"][q]
    ptr = np.r_[0, np.cumsum(size)]
    n = ptr[-1]
    direct_features = np.zeros((n, 4 + 4 + 4 + 4 + 8 + 3))
    raw = np.zeros((n, 4 * 3 + 2))
    changes = np.zeros((n, 4 * 2))
    for j, k in enumerate(slot[q]):
        if k < 0:
            continue
        c = curves[k]
        length = size[j]
        check(c.start == d["lo"][q, j] and c.stop == d["hi"][q, j] and c.stop - c.start == length)
        s = c.signal
        seq = np.column_stack([s[:, -1], s[:, -4:].mean(1), s[:, 13], s[:, 20]])
        begin = z["ptr"][k]
        end = z["ptr"][k + 1]
        rows = slice(ptr[j], ptr[j + 1])
        direct_features[rows, :16] = np.column_stack(
            [v[begin:end, 0], v[begin:end, 2], word[begin:end, 0], word[begin:end, 2]]
        )
        direct_features[rows, 16:24] = np.r_[seq[0], seq[-1]]
        direct_features[rows, 24:] = [z["score"][k], ll[k, 0], ll[k, 2]]
        edges = np.diff(c.axis)
        check((edges > 0).all() and edges.sum() == length)
        idx = np.repeat(np.arange(len(edges)), edges)
        w = edges[idx, None]
        offset = (np.arange(c.start, c.stop) - c.axis[idx] + 0.5) / w[:, 0]
        low, high = seq[idx], seq[idx + 1]
        raw[rows] = np.column_stack(
            [low, high, high * offset[:, None] + low * (1 - offset[:, None]), w, offset]
        )
        changes[rows] = np.column_stack([high - low, (high - low) / w])
    return direct_features, raw, changes


def features(source, candidates, curves, q, question, verify=False):
    _, d, _, _, slot, _, _, guard, *_ = candidates
    lo = d["lo"][q]
    hi = d["hi"][q]
    size = hi - lo
    group = np.repeat(np.arange(len(lo)), size)
    local = np.arange(len(group)) - np.repeat(np.cumsum(size) - size, size)
    pos = lo[group] + local
    check((pos >= 0).all() and (pos < hi[group]).all() and len(lo) == 32)
    question_set = set(question)
    query = Counter(question)
    seen = {}
    coord = []
    ids = []
    for i, k in enumerate(pos):
        for t in source.words[k]:
            ids.append(seen.setdefault(t, len(seen)))
            coord.append(i)
    ix = np.asarray(ids, dtype="i")
    addr = np.asarray(coord, dtype="i")
    order = np.argsort(ix, kind="stable")
    types = list(seen)
    ct = np.bincount(ix, minlength=len(types))
    starts = np.cumsum(ct) - ct
    check((ct > 0).all())
    copies = np.minimum(COPIES, ct)
    entry = np.repeat(np.arange(len(ct)), copies)
    ranks = 1 + np.arange(len(entry)) - np.repeat(np.cumsum(copies) - copies, copies)
    features = {"rank": ranks}
    breaks = []

    def add(key, t, mean=False):
        vals = np.asarray(t)
        if vals.ndim == 1:
            vals = vals[:, None]
        check(len(vals) == len(group))
        values = vals[addr[order]]
        for k, r in (
            ("max", np.maximum.reduceat(values, starts, axis=0)),
            ("mean", np.add.reduceat(values, starts, axis=0) / ct[:, None] if mean else None),
        ):
            if r is not None:
                for i, col in enumerate(r.T):
                    features[f"{key}_{k}_{i}"] = col[entry]

    shapes = np.array(
        [
            (
                len(t),
                t.isnumeric(),
                t.isalpha(),
                source.counts[t],
                query[t],
                int(t in question_set),
                any(c.isdigit() for c in t),
                int(t.endswith("ed")),
                int(t.endswith("ing")),
                int(t.endswith("ly")),
            )
            for t in types
        ],
        "d",
    )
    for j, a in enumerate(shapes.T):
        features["type_" + str(j)] = a[entry]
    features["frequency"] = ct[entry]
    features["concentration"] = ct[entry] / shapes[entry, 3]
    features["query_size"] = np.full(len(entry), len(question))
    features["query_unique"] = np.full(len(entry), len(question_set))
    for t in ORDERS:
        features["ask_" + t] = np.full(len(entry), float(t in question_set))
    mark = np.bincount(addr, weights=shapes[ix, 5], minlength=len(group))
    inf = np.bincount(addr, weights=shapes[ix, 5] / np.sqrt(shapes[ix, 3]), minlength=len(group))
    location = np.ravel(pos)
    sentence = guard.sentence[location]
    add(
        "shape",
        np.column_stack(
            [
                guard.blocked[sentence],
                guard.cue[location],
                [source.raw[i][0].isupper() for i in pos],
                [source.raw[i].isupper() for i in pos],
                -np.minimum(pos - guard.bounds[sentence], guard.bounds[sentence + 1] - pos - 1),
                -(guard.bounds[sentence + 1] - guard.bounds[sentence]),
                -np.minimum(local, size[group] - local - 1),
                local / size[group],
                pos / len(source.raw),
            ]
        ),
        True,
    )
    base = np.column_stack([d[k][q] for k in KEYS])
    add(
        "region",
        np.column_stack([base, base[:, :4] - base[:, :4].max(0), -(np.arange(32)), slot[q] >= 0])[
            group
        ],
        True,
    )
    start, stop = d["coords"][q, :, :2].astype("i").T
    dist = np.maximum(0, np.maximum(start[group] - pos, pos + 1 - stop[group]))
    arg = d["starts"][q]
    mass = np.zeros(len(group))
    for j, row in enumerate(arg):
        a, b, v = row.T
        here = pos[group == j, None]
        mass[group == j] = (((a <= here) & (here < b)) * v).sum(1)
    near = np.exp(-dist / 5.0)
    add(
        "answers",
        np.column_stack(
            [
                -dist,
                near,
                mass,
                near * base[group, 1],
                (dist == 0),
                (dist == 0) * np.maximum(0, base[group, 1] + 4),
                -np.abs(pos - d["peak"][q, group]),
                -np.abs(pos - d["locus"][q, group]),
            ]
        ),
        True,
    )
    for width in (2, 9):
        add(f"density_{width}", smooth(np.column_stack([mark, inf]), group, width), True)
    breaks.append(len(features))
    a, b, c = word_signals(q, candidates, curves)
    add("previous", a[:, :16])
    add("terminal", a[:, 16:])
    breaks.append(len(features))
    add("raw", b)
    breaks.append(len(features))
    add("change", c)
    drive = np.column_stack(
        [
            c[:, 4].clip(min=0),
            (-c[:, 4]).clip(min=0),
            c[:, 5].clip(min=0),
            (-c[:, 5]).clip(min=0),
            a[:, 4],
            a[:, 12],
            mass,
            inf,
        ]
    )
    for width in SCALES:
        add(f"box_{width}", smooth(drive, group, width))
    breaks.append(len(features))
    for width in SCALES:
        left, right = carry(drive, group, width)
        if verify:
            u, w = direct(drive, group, width)
            check(
                np.allclose(left, u, rtol=0, atol=1e-10)
                and np.allclose(right, w, rtol=0, atol=1e-10)
            )
        add(f"flow_{width}", np.column_stack([left, right]))
    breaks.append(len(features))
    x = np.ascontiguousarray(np.column_stack(list(features.values())), dtype="f")
    return Types(
        [types[i] for i in entry],
        ranks.astype("i1"),
        question_set,
        x,
        tuple(breaks),
        tuple(features),
    ).audit()
