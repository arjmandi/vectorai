"""Exact ranks of sparse incidence matrices for intervals of a passage."""

from collections import defaultdict
from math import gcd

import numpy as np

from .rowan import check
from .walnut import rank_mod

LIMITS = (1, 4, 8, 16, 30)


def support(words):
    """Integer identifiers for (word, occurrence). Tallies reset at a new interval."""
    seen = {}
    out = []
    for w in words:
        j = seen.get(w, 0)
        seen[w] = j + 1
        out.append((w, j))
    return frozenset(out)


class Basis:
    """Successive differences span the same row space when the first row is included."""

    def __init__(self):
        self.rows = {}
        self.last = frozenset()
        self.bits = 0

    def add(self, keys):
        check(keys and (not self.last or len(keys) == len(self.last)))
        x = dict.fromkeys(keys - self.last, 1)
        x.update(dict.fromkeys(self.last - keys, -1))
        self.last = keys
        while x:
            j = max(x)
            other = self.rows.get(j)
            if other is None:
                g = gcd(*x.values())
                if x[j] < 0:
                    g = -g
                if g != 1:
                    x = {i: z // g for i, z in x.items()}
                self.rows[j] = x
                self.bits = max(self.bits, max(map(abs, x.values())).bit_length())
                return True
            a, b = x[j], other[j]
            if b != 1:
                g = gcd(a, b)
                a //= g
                b //= g
                if b != 1:
                    x = {i: z * b for i, z in x.items()}
            for i, z in other.items():
                t = x.get(i, 0) - a * z
                if t:
                    x[i] = t
                else:
                    del x[i]
        return False

    def verify(self, keys):
        ix = {w: i for i, w in enumerate(set().union(*keys))}
        arr = np.zeros((len(keys), len(ix)), np.int64)
        for t, row in enumerate(keys):
            arr[t, [ix[w] for w in row]] = 1
        r = len(self.rows)
        check(all(j == max(k) and k[j] > 0 for j, k in self.rows.items()))
        check(any(rank_mod(arr, p) == r for p in (1000003, 1000033, 1000037)))


def analyze(text, positions, normalize, audit=False, caps=LIMITS):
    pos = np.asarray(positions)
    n = len(pos)
    check(isinstance(text, str) and n > 0 and pos.shape == (n, 2) and pos.dtype.kind in "iu")
    check(
        (pos[:, 0] >= 0).all()
        and (pos[:, 0] < pos[:, 1]).all()
        and (pos[:, 1] <= len(text)).all()
        and (np.diff(pos[:, 0]) >= 0).all()
        and (np.diff(pos[:, 1]) >= 0).all()
    )
    check(caps and caps[0] >= 1 and tuple(sorted(set(caps))) == tuple(caps))
    left, right = pos.T.tolist()
    vocab = {}
    ordered = set()
    unique = defaultdict(set)
    bases = defaultdict(Basis)
    raw = valid = 0
    rows = []
    for width in range(1, caps[-1] + 1):
        for i in range(n - width + 1):
            t = text[left[i] : right[i + width - 1]]
            raw += 1
            q = normalize(t)
            if not q:
                continue
            valid += 1
            # First-seen IDs preserve a useful spatial pivot order.
            words = tuple(vocab.setdefault(v, len(vocab)) for v in q)
            if words in ordered:
                continue
            ordered.add(words)
            v = support(words)
            b = len(v)
            if v in unique[b]:
                continue
            unique[b].add(v)
            bases[b].add(v)
        if width in caps:
            if audit:
                for size, g in bases.items():
                    g.verify(unique[size])
            bags = sum(len(a) for a in unique.values())
            rank = sum(len(b.rows) for b in bases.values())
            r = min(n, width)
            check(raw == n * r - r * (r - 1) // 2 and rank <= bags <= len(ordered) <= valid <= raw)
            rows.append(
                dict(
                    width=width,
                    positions=n,
                    raw=raw,
                    nonempty=valid,
                    ordered=len(ordered),
                    bags=bags,
                    rank=rank,
                    vocab=len(vocab),
                    highest=max(unique, default=0),
                    pivot_bits=max((b.bits for b in bases.values()), default=0),
                    audited=int(audit),
                    blocks=len(bases),
                )
            )
    return rows
