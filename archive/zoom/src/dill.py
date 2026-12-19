"""Literal highlights from path marginals and multiset answer votes. No evaluation keys."""

from collections import Counter
from dataclasses import dataclass
from itertools import chain
from math import log

import numpy as np

from .azalea_scope import Guard
from .guten import check
from .native import extension

CAPS = (8, 12, 16, 24, 32, 48)
LAWS = ("local", "level", "global", "unique", "neighbors", "paths")
RULES = tuple(
    f"{key}_{cap}" for key in ("first", "longest", "question", "rare") for cap in CAPS
) + tuple(f"{key}_{score}" for key in LAWS for score in ("raw", "novel"))
GUARDS = ("cue", "sentence")
TAGS = tuple(g + "_" + m for g in GUARDS for m in RULES)
MAX = len(RULES)
PRIMARY = TAGS.index("cue_paths_novel")


def law(edges, replies):
    """Compress equivalent replies after computing weights for all displays."""
    a, b = [v.astype("i8") for v in edges]
    n, m = a.shape
    p = b.shape[1]
    total = n + m + p
    check(m == b.shape[0] and len(replies) == total)
    members = {}
    ix = np.array([members.setdefault(k, len(members)) for k in replies])
    atoms = np.eye(len(members))[ix]
    z = np.arange(total)
    left, c, r = np.split(z, [n, n + m])
    co = np.zeros((total, total), "i8")
    # Cross-level pairs specify everything except the third node.
    co[np.ix_(left, c)] = a * b.sum(1)
    co[np.ix_(c, r)] = b * a.sum(0)[:, None]
    co[np.ix_(left, r)] = a @ b
    co += co.T
    np.fill_diagonal(co, co.sum(0) // 2)
    alive = co.sum(0) > 0
    check(np.array_equal(3 * np.diag(co), co.sum(0)) and alive.any())
    co[~alive, ~alive] = 1
    adj = (co > 0).astype("d")
    # Include compatible pairs without a complete path as well.
    adj[np.ix_(left, c)] = a
    adj[np.ix_(c, left)] = a.T
    adj[np.ix_(c, r)] = b
    adj[np.ix_(r, c)] = b.T
    levels = np.repeat(np.arange(3), [n, m, p])
    weights = np.stack(
        [
            atoms,
            (levels[:, None] == levels) @ atoms,
            np.broadcast_to(atoms.sum(0), atoms.shape),
            np.ones_like(atoms),
            adj @ atoms,
            co @ atoms,
        ],
        axis=-1,
    )
    weights /= weights.sum(1, keepdims=True)
    check(np.isfinite(weights).all() and np.allclose(weights.sum(1), 1.0))
    return list(members), weights, alive


def direct_paths(edges, replies, start):
    """Independent enumeration for checking one conditional distribution."""
    a, b = edges
    left, middle = a.shape
    rows = Counter()
    for j in range(middle):
        for i in np.flatnonzero(a[:, j]):
            for k in np.flatnonzero(b[j]):
                path = (i, j + left, k + left + middle)
                if start in path:
                    rows.update(replies[t] for t in path)
    if not rows:
        rows[replies[start]] = 1
    return {k: v / rows.total() for k, v in rows.items()}


@dataclass
class Source:
    words: list
    bounds: np.ndarray
    guard: Guard
    freq: Counter

    @classmethod
    def make(cls, shelf, normalize):
        words = [tuple(normalize(w)) for c in shelf.chunks for w in c.split()]
        check(len(words) == shelf.n)
        freq = Counter(chain.from_iterable(words))
        check(freq == Counter(x for c in shelf.chunks for x in normalize(c)))
        return cls(words, shelf.ptr, Guard.from_shelf(shelf), freq)

    def structure(self, case):
        parts = []
        for j, view in enumerate(chain.from_iterable(case.graph.levels)):
            for a, b in view:
                i = self.bounds.searchsorted(a, "right")
                while a < b:
                    end = min(b, self.bounds[i])
                    parts.append((j, int(a), int(end)))
                    a = end
                    i += 1
        return parts

    def solve(self, case, question, docs, weights):
        ids = {}

        def encode(t):
            return [ids.setdefault(w, len(ids)) for w in t]

        tok = []
        slices = {}
        windows = []
        source = []
        for j, a, b in self.structure(case):
            if (a, b) not in slices:
                slices[a, b] = len(tok)
                tok.extend(encode(words) for words in self.words[a:b])
                source.extend(range(a, b))
            lo = slices[a, b]
            windows.append((j, a, lo, lo + b - a))
        g = self.guard
        x = np.asarray(source, "i8")
        boundaries = np.column_stack(
            [
                (g.left[x] == x).astype("i") + (g.bounds[g.sentence[x]] == x),
                (g.right[x + 1] == x + 1).astype("i") + (g.bounds[g.sentence[x] + 1] == x + 1),
            ]
        )
        q = encode(question)
        answers = [encode(doc) for doc in docs]
        scale = len(self.words) + 1
        rare = [1 + log(scale / (1 + self.freq[t])) for t in ids]
        windows = np.asarray(windows, "i").reshape(-1, 4)
        loc, scores = extension("dill").search(tok, q, rare, windows, boundaries, answers, weights)
        n = sum(case.graph.widths)
        check(loc.shape == (n, 2, MAX, 2) and scores.shape == (n, 2, MAX))
        check(np.isfinite(scores).all())
        check((loc[..., 1] - loc[..., 0] <= 48).all())
        check((scores[:, 0, 24:] >= scores[:, 1, 24:] - 1e-10).all())
        return loc.reshape(n, -1, 2), scores.reshape(n, -1)

    def confirm(self, case, loc):
        """Check source membership and boundaries separately from native selection."""
        g = self.guard
        a, b = loc.transpose(2, 0, 1)
        good = (a == 0) & (b == 0)
        for j, left, r in self.structure(case):
            good[j] |= (a[j] >= left) & (a[j] < b[j]) & (b[j] <= r)
        check(good.all() and (b - a <= np.tile([*CAPS] * 4 + [48] * 12, 2)).all())
        check((g.left[a] == a).all() and (g.right[b] == b).all())
        enough = np.r_[False, np.diff(g.sentence) != 0, True]
        enough[0] = True
        check(enough[loc[:, MAX:]].all())

    def propose(self, case, question, audit=False):
        replies = list(chain.from_iterable(case.answers()))
        docs, weights, alive = law(case.graph.edges, replies)
        loc, scores = self.solve(case, question, docs, weights)
        self.confirm(case, loc)
        if audit:
            # One node per width. Enumerate paths and compute expected F1 directly.
            for j in np.cumsum([0, *case.graph.widths[:-1]]):
                d = direct_paths(case.graph.edges, replies, j)
                check(np.allclose([d.get(z, 0.0) for z in docs], weights[j, :, -1]))
                for col in (MAX - 2, MAX - 1):
                    a, b = loc[j, col]
                    banned = set(question) if col == MAX - 1 else set()
                    target = Counter(w for t in self.words[a:b] for w in t if w not in banned)
                    val = 0.0
                    for t, p in d.items():
                        other = Counter(w for w in t if w not in banned)
                        val += (
                            p
                            * 2
                            * (target & other).total()
                            / max(target.total() + other.total(), 1)
                        )
                    check(abs(val - scores[j, col]) < 1e-10)
        return loc, alive
