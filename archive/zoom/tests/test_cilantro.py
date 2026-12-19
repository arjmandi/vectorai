import random
from collections import Counter
from functools import lru_cache

import numpy as np
import pytest

from src.azalea_scope import Guard
from src.cilantro import PIECES, WIDTHS, Index, summarize
from src.dill import Source


def source(words, parts=None):
    rows = [tuple(w.strip(".").split("_")) if w != "*" else () for w in words]
    return Index.make(
        Source(rows, np.asarray([0, *(parts or []), len(words)]), Guard.make(words), Counter())
    )


def brute(idx, y, q):
    p = idx.ptr
    code = dict(idx.code)
    t = [code.setdefault(w, len(code) + 1) for w in y]
    banned = {code.get(w, -99) for w in q}

    def fresh(seq):
        return [i for i in seq if i not in banned]

    def f1(a, b):
        return 2 * (Counter(a) & Counter(b)).total() / max(1, len(a) + len(b))

    best = np.zeros((4, 3, 4))
    dist = np.full((len(y), len(y) + 1), 225)
    for i in range(len(p) - 1):
        for j in range(i + 1, min(len(p), i + 225)):
            u = idx.x[p[i] : p[j]].tolist()
            if not u:
                continue
            val = [f1(u, t), f1(fresh(u), fresh(t)), int(u == t), int(Counter(u) == Counter(t))]
            for k in range(4):
                if k < 2 and (idx.left[i] != i or idx.right[j] != j):
                    continue
                if k % 2 == 0 and idx.part[i] != idx.part[j - 1]:
                    continue
                if k == 0:
                    for m in range(len(y)):
                        if u == t[m : m + len(u)]:
                            dist[m, m + len(u)] = min(dist[m, m + len(u)], j - i)
                for z, w in enumerate(WIDTHS):
                    if j - i <= w:
                        best[k, z] = np.maximum(best[k, z], val)

    @lru_cache(None)
    def rec(m, k, w, allow):
        if m == len(t):
            return 0
        cost = rec(m + 1, k, w, allow) + int(not allow or y[m] not in q)
        if k:
            for j in range(m + 1, len(t) + 1):
                if dist[m, j] <= w:
                    cost = min(cost, rec(j, k - 1, w - dist[m, j], allow))
        return cost

    _, a, g, h, c = idx.search(q, y)
    assert np.array_equal(a, best)
    assert np.array_equal(c, dist)
    for rule, v in enumerate([g, h]):
        for i, k in enumerate(PIECES):
            for j, w in enumerate(WIDTHS):
                assert v[i, j] == rec(0, k, w, rule)


def test_enumerated():
    rng = random.Random(741732)
    for _ in range(80):
        w = rng.choices(
            ["Alpha", "*", "not", "lost", "lost", "End.", "Delta", "lost_Sea", "*"],
            k=rng.randint(3, 19),
        )
        q = rng.choices(["Alpha", "lost", "*", "not", "gone"], k=3)
        y = rng.choices(["Alpha", "not", "lost", "End", "Sea", "lost", "gone"], k=rng.randint(1, 7))
        brute(source(w, [rng.randint(1, len(w) - 1)]), y, q)


def test_widths_and_closure():
    i = source(
        ["Alpha", "*", "Bravo."]
        + ["Not"]
        + ["*"] * 53
        + ["End.", "Delta"]
        + ["*"] * 135
        + ["End."],
        [24, 80],
    )
    r = summarize(i, ["Not"], ["Not", "End"])
    assert r["guard_chunk_224"]["em"] == 0 and r["guard_book_112"]["em"] == 1
    assert r["guard_book_48"]["em"] == 0 and r["raw_book_48"]["em"] == 0
    assert summarize(i, [], ["Delta", "End"])["guard_book_224"]["em"] == 1
    assert summarize(i, [], ["Delta", "End"])["guard_book_112"]["em"] == 0


def test_repeated_reordered_and_free():
    s = source(["Blue", "*", "Red"])
    z = summarize(s, ["Leaf"], ["Red", "Blue", "Red", "Leaf"])
    assert z["info"]["missing"] == 2 and z["info"]["subsequence"] == 0
    assert z["splice_4_48"]["supplied"] == 1 and z["splice_4_48"]["free_exact"] == 1
    assert z["splice_1_48"]["supplied"] == 2 and z["splice_2_48"]["supplied"] == 1
    z = summarize(s, [], ["Red", "Blue"])
    assert z["guard_chunk_48"]["bag"] == 1 and z["guard_chunk_48"]["em"] == 0
    assert z["splice_2_48"]["exact"] == 1


def test_empty_and_multi():
    brute(source(["*", "*"]), ["new"], ["new"])
    z = summarize(source(["one_two_three"]), [], ["two"])
    assert z["info"]["substring"] and not z["info"]["whole"]
    assert z["splice_any_224"]["supplied"] == 1
    with pytest.raises(ValueError):
        source(["a"]).search([], [])
