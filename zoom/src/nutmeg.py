"""Recover structural boundaries on every visible word, without consulting human choices."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .caraway_scope import APOS_ONLY, APOSTR, CUT, END, EXCLUDE, ORIGINAL, STOPS, WIDE, Scope
from .guten import check
from .tulip_grade import OUTSIDE

RULES = ("cue", "wide", "top", "blocks", "original", "conservative", "top_safe")
PRIMARY = RULES.index("conservative")
BASE = RULES.index("wide")
FIELDS = (
    "pages",
    "words",
    "candidates",
    "top_level",
    "top_edges",
    "block_edges",
    "split_words",
    "original_markers",
    "all_markers",
    "hard_markers",
    "separated_bonds",
    "wide_released",
    "original_released",
    "hard_released",
    "harder_than_wide",
    "legal",
    "atoms",
    "longest",
    "over48",
    "over112",
    "over224",
)


@lru_cache(maxsize=60000)
def sensitive(w):
    # Applied only to words already marked as part of the wide extension.
    return w.casefold() in STOPS or bool(EXCLUDE.search(w)) or not OUTSIDE.search(w)


def hard_markers(words, bits):
    n = len(words)
    hard = (bits & ORIGINAL) != 0
    bonds = np.zeros(n + 1, bool)
    for i in np.flatnonzero(bits & WIDE):
        w = words[i]
        if sensitive(w):
            hard[i] = True
        if i and words[i - 1].casefold().endswith("n"):
            size = (
                2
                if w in APOSTR and i + 1 < n and words[i + 1].casefold() == "t"
                else (1 if w.casefold() in APOS_ONLY else 0)
            )
            if size:
                hard[i - 1 : i + size] = True
                bonds[i : i + size] = True
    check((bits[hard] & (ORIGINAL | WIDE)).all() and not (bonds[1:] & ((bits & END) != 0)).any())
    return hard, bonds


@dataclass
class Cuts:
    valid: np.ndarray
    left: np.ndarray
    right: np.ndarray

    @classmethod
    def make(cls, *layers):
        ok = np.logical_and.reduce([g.valid for g in layers])
        check(ok[0] and ok[-1])
        i = np.arange(len(ok), dtype="i")
        a = np.maximum.accumulate(np.where(ok, i, 0))
        b = np.minimum.accumulate(np.where(ok, i, len(i) - 1)[::-1])[::-1]
        check(np.array_equal(a[b], b) and np.array_equal(b[a], a))
        return cls(ok, a, b)

    def close(self, a, b):
        check(0 <= a < b < len(self.valid))
        return int(self.left[a]), int(self.right[b])


def edges(p, bonds, top):
    valid = (p.a < p.b) & ((p.cs[:, 2] != 0) if top else True)
    e = np.zeros(len(p.ids) + 1, bool)
    e[p.a[valid]] = True
    e[p.b[valid]] = True
    e[0] = e[-1] = False
    e &= ~bonds
    e[1:] &= (p.bits & CUT) == 0
    ix = np.flatnonzero(e)
    check((p.ids[ix - 1] < p.ids[ix]).all())
    return e


def refine(bits, cuts):
    refined = bits.copy()
    refined[cuts[1:]] |= END
    return Scope.make(refined, "wide")


@dataclass
class Structure:
    guards: tuple
    core: Scope
    top: np.ndarray
    edges: np.ndarray
    hard: np.ndarray
    bonds: np.ndarray

    @classmethod
    def make(cls, p):
        bits = p.bits
        raw = Scope.make(bits, "cue")
        wide = Scope.make(bits, "wide")
        markers, bonds = hard_markers(p.w, bits)
        hard = Scope.make((bits & (CUT | END)) | (markers.astype("u1") * ORIGINAL), "cue")
        top = edges(p, bonds, True)
        all_edges = edges(p, bonds, False)
        check((top <= all_edges).all())
        g = refine(bits, top)
        b = refine(bits, all_edges)
        guards = (raw, wide, g, b, Cuts.make(b, raw), Cuts.make(b, hard), Cuts.make(g, hard))
        for index, u in enumerate(guards):
            check((wide.valid <= u.valid).all() and not (u.valid[1:] & ((bits & CUT) != 0)).any())
            if index > 0:
                check(not u.valid[bonds].any())
        for lower, upper in ((2, 3), (4, 3), (4, 0), (5, 4), (6, 2), (6, 5)):
            check((guards[lower].valid <= guards[upper].valid).all())
        check((guards[5].valid <= hard.valid).all() and (guards[6].valid <= hard.valid).all())
        return cls(guards, hard, top, all_edges, markers, bonds)

    def counts(self, p):
        raw, wide = self.guards[:2]
        prefix = (
            1,
            len(p.ids),
            int((p.a < p.b).sum()),
            int(((p.cs[:, 2] != 0) & (p.a < p.b)).sum()),
            int((self.top & ~wide.edge).sum()),
            int((self.edges & ~wide.edge).sum()),
            int(((p.bits & CUT) != 0).sum()),
            int(raw.cue.sum()),
            int(wide.cue.sum()),
            int(self.hard.sum()),
            int(self.bonds.sum()),
        )
        data = []
        for g in self.guards:
            f = g.valid
            sizes = np.diff(np.flatnonzero(f))
            data.append(
                (
                    *prefix,
                    (f & ~wide.valid).sum(),
                    (f & ~raw.valid).sum(),
                    (f & ~self.core.valid).sum(),
                    (wide.valid & ~f).sum(),
                    f.sum(),
                    (sizes > 1).sum(),
                    int(sizes.max(initial=0)),
                    *(sizes[sizes > w].sum() for w in (48, 112, 224)),
                )
            )
        v = np.asarray(data, "i8")
        check(v.shape == (len(RULES), len(FIELDS)) and (v >= 0).all())
        return v

    def stamp(self, m):
        for g in self.guards:
            m.update(np.packbits(g.valid).tobytes())
        for a in (self.core.valid, self.top, self.edges, self.hard, self.bonds):
            m.update(np.packbits(a).tobytes())


def merged(x):
    v = np.asarray(x)
    check(v.ndim == 3 and v.shape[1:] == (len(RULES), len(FIELDS)))
    y = v.sum(0)
    j = FIELDS.index("longest")
    y[:, j] = v[:, :, j].max(0)
    return y
