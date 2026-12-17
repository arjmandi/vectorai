from collections import Counter
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from src.lily_words import Seen, groups, stats


def fake(words, pieces, ident=5):
    reply = SimpleNamespace(generated=len(words), tokens=80, abstain=not words, question=ident)
    e = SimpleNamespace(
        parts=pieces,
        counts=Counter(w for t in pieces for w in t),
        pairs=set(),
        cover=lambda a: np.ones(16),
    )
    return Seen(reply, SimpleNamespace(answer=words, passages=e, features=np.arange(133)))


def test_rows_and_unseen():
    w = [
        fake("a a b".split(), [["a", "b"]]),
        fake(["c", "a"], [["b", "c"]]),
        fake(["never"], [["a", "z"]]),
    ]
    v = stats(["why", "a"], {"why"}, w[:2])
    keys, x, b, z = v
    assert keys == [("a", 1), ("a", 2), ("b", 1), ("c", 1)] and x.shape == (4, 145)
    assert b.sum(0).tolist() == [3, 2, 0, 0] and z.shape[0] == 2
    w[2].view.answer = ("unseen",)
    again = stats(["why", "a"], {"why"}, w[:2])
    assert all(np.array_equal(r, t) for r, t in zip(v[1:], again[1:], strict=True))
    with pytest.raises(ValueError):
        stats([], set(), [w[0], fake([], [], 9)])


def test_empty():
    terms, x, p, y = stats([], set(), [fake([], []), fake([], [])])
    assert not terms and x.shape == (0, 145) and p.shape == (0, 4)
    assert y.shape[0] == 2 and np.isfinite(y).all()


def test_full_orders():
    q = [[sum(1 << j for j in p[:i]) for i in range(1, 5)] for p in permutations(range(4))]
    h = groups(q)
    assert Counter(map(len, h)) == {2: 12, 3: 24, 4: 24}
    with pytest.raises(ValueError):
        groups([[3, 3]])
