"""Non-regression constraints on all possible literal hits, without marks."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .acacia_decision import LAST, MAIN, forecast_names, names
from .acacia_features import PANEL, overlap
from .acacia_flow import Q
from .guten import WIDTHS, check
from .mimosa_views import POLICIES, PRIME
from .sycamore_display import NAMES

BASES = ("original", "corrected", "ridge", "trees", "sentence", "guard", "copy")
DIAGNOSTICS = ("independent", "direct_43", "union_1200")
MODES = ("physical", "literal")
RULES = ("score", "patterns")
MOVES = tuple(f"{a}__{k}__{s}" for a in BASES for k in MODES for s in RULES)
POLICY = "original__literal__score"
CONTROLS = ("free__score", "free__patterns", "raw__coupled", "final__coupled")
READERS = (*MOVES, *CONTROLS, *("base__" + a for a in BASES))
FILTERS = tuple(f"{a}__{k}" for a in (*BASES, *DIAGNOSTICS) for k in MODES)
OFFSET = len(POLICIES)


def anchors(r, v, pick):
    programs = names(pick)
    paths = v["choices"].reshape(-1, 3)
    raw = PANEL[pick]
    a = [
        paths[programs.index(key)]
        for key in (raw + "__coupled", MAIN, "ridge_01__forward", "tree_64__coupled")
    ]
    b = [
        r.votes[POLICIES.index(PRIME)],
        r.votes[POLICIES.index("aligned_transport_guard_first1024__coupled")],
        r.votes[OFFSET + NAMES.index("sentences_copy_gentle_100_0__coupled")],
    ]
    both = np.array(a + b, "i")
    others = (
        paths[[programs.index(raw + "__independent")]],
        paths[[*range(42), programs.index(LAST + "__independent")]],
        r.votes,
    )
    check(both.shape == (7, 3) and [len(a) for a in others] == [1, 43, 1200])
    return both, others


@dataclass
class Paths:
    count: int
    eligible: np.ndarray
    paths: np.ndarray


def solve(allowed, contained, scores):
    """Two-sided feasibility and exact best triples for any additive ranking."""
    n = len(contained)
    check(allowed.shape == (3, n) and allowed.dtype == contained.dtype == np.dtype(bool))
    check(scores.shape[1] == n and scores.dtype == np.dtype("i8"))
    middle = np.flatnonzero(allowed[1])
    left = contained[:, middle].T & allowed[0]
    right = contained[middle] & allowed[2]
    count = int(left.sum(1, dtype="i8") @ right.sum(1, dtype="i8"))
    ok = left.any(1) & right.any(1)
    left, right, middle = left[ok], right[ok], middle[ok]
    feasible = np.zeros_like(allowed)
    feasible[0] = left.any(0)
    feasible[1, middle] = True
    feasible[2] = right.any(0)
    choices = np.full((len(scores), 3), -1, "i")
    if len(middle):
        for i, a in enumerate(scores):
            first = np.where(left, a, -1).argmax(1)
            last = np.where(right, a, -1).argmax(1)
            value = a[first] + a[middle] + a[last]
            j = int(np.lexsort((last, middle, first, -value))[0])
            choices[i] = (first[j], middle[j], last[j])
    check(bool(count) == bool(len(middle)) and count <= n**3)
    return Paths(count, feasible, choices)


def rankings(values, mass, n):
    check(values.shape == mass.shape and 0 <= values.min() <= values.max() <= Q)
    check(0 <= mass.min() <= mass.max() <= n)
    check(3 * ((3 * int(n) + 1) * Q + n + Q) < 2**63)
    u, v = values.astype("i8"), mass.astype("i8")
    return np.stack((u * (3 * n + 1) + v, v * (3 * Q + 1) + u))


def languages(docs):
    check(all(s.strip() and "\0" not in s for d in docs for s in d))
    text = ["\0".join(d) for d in docs]

    @lru_cache(maxsize=None)
    def includes(piece):
        return np.fromiter((piece in t for t in text), bool, len(text))

    @lru_cache(maxsize=None)
    def contained(i):
        matches = np.ones(len(docs), bool)
        for t in docs[i]:
            matches &= includes(t)
        return matches

    return contained


def restrict(anchor, physical, language, mask, h, packed):
    """Intersect the stored outcome bits. Also search the source fragments directly."""
    accepted = []
    literals = []
    needed = []
    for ids in anchor.T:
        keys = np.unique(ids)
        by_word = physical[keys].all(0)
        by_text = np.ones(len(physical), bool)
        for x in keys:
            by_text &= language(int(x))
            if not by_text.any():
                break
        which = h[:, keys].any(1)
        bits = np.bitwise_and.reduce(packed[which], axis=0)
        exact = np.unpackbits(bits.view("u1"), bitorder="little")[: len(by_word)].astype(bool)
        check(np.array_equal(exact, by_text) and np.all(by_word <= exact))
        accepted.append(by_word)
        literals.append(exact)
        needed.append(int(which.sum()))
    return (np.asarray(accepted) & mask, np.asarray(literals) & mask), np.array(needed)


def decision(r, v, pick):
    base, special = anchors(r, v, pick)
    sizes = r.shape[:, 0]
    valid = sizes[None, :] <= np.array(WIDTHS)[:, None]
    physical = overlap(r.views, sizes) == sizes[:, None]
    check(physical[base[:, :-1], base[:, 1:]].all() and (sizes[base] <= WIDTHS).all())
    language = languages(r.source)
    h = r.outcome.flags()
    mass = h.sum(0, dtype="i8")
    score = v["values"][:, forecast_names(pick).index(LAST)]
    values = rankings(score, mass, len(h))
    free = solve(valid, physical, values)
    selected, counts, eligible, extra, masks = [], [], [], [], []
    for j, anchor in enumerate([*(z[None, :] for z in base), *special]):
        allowed, need = restrict(anchor, physical, language, valid, h, r.outcome.bits)
        for a in allowed:
            z = solve(a, physical, values)
            if j < len(base):
                check(z.count and z.eligible[np.arange(3), anchor[0]].all())
                selected.extend(z.paths)
            counts.append(z.count)
            eligible.append(z.eligible.sum(1))
            masks.append(z.eligible)
            extra.append((z.eligible & (mass > need[:, None])).sum(1))
    choices = np.asarray([*selected, *free.paths, *base[:2], *base], "i")
    check(choices.shape == (len(READERS), 3) and choices.min() >= 0)
    check((sizes[choices] <= WIDTHS).all() and physical[choices[:, :-1], choices[:, 1:]].all())
    check(not r.shape[choices, 4].any())
    n = np.asarray(counts, "i8")
    check((n[::2] <= n[1::2]).all())
    return dict(
        counts=n,
        eligible=np.array(eligible, "i2"),
        strict=np.array(extra, "i2"),
        choices=choices.astype("i2"),
        words=sizes[choices].astype("i2"),
        opportunity=np.stack(masks),
    )


def grade(d, hit):
    actual = hit[d["choices"]]
    reachable = np.any(d["opportunity"] & hit[None, None, :], -1)
    check(np.all(actual[:, :-1] <= actual[:, 1:]))
    check(np.all(reachable[:, :-1] <= reachable[:, 1:]))
    for j in range(len(BASES)):
        anchor = actual[-len(BASES) + j]
        for k in range(len(MODES)):
            i = 2 * j + k
            check(np.all(anchor <= actual[2 * i : 2 * i + 2]))
            check(np.all(actual[2 * i : 2 * i + 2] <= reachable[i]))
    return dict(hit=actual, possible=reachable)
