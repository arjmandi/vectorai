from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from src.acacia import inventory
from src.acacia_flow import Q
from src.dogwood import BASES, READERS, decision, grade, languages, rankings, restrict, solve


def test_lexicographic_integer_search_all_triples():
    rng = np.random.default_rng(540)
    for n in range(1, 10):
        for _ in range(80):
            mask = rng.integers(0, 2, (3, n), dtype=bool)
            cont = rng.integers(0, 2, (n, n), dtype=bool)
            value = rng.integers(0, 5, n, dtype="i8")
            mass = rng.integers(0, 7, n, dtype="i8")
            s = rankings(value, mass, 6)
            a = solve(mask, cont, s)
            paths = [
                u
                for u in product(*map(np.flatnonzero, mask))
                if cont[u[0], u[1]] and cont[u[1], u[2]]
            ]
            assert a.count == len(paths)
            eligible = np.zeros_like(mask)
            for u in paths:
                eligible[np.arange(3), u] = True
            assert np.array_equal(a.eligible, eligible)
            if not paths:
                assert np.all(a.paths == -1)
                continue
            for j, (first, last) in enumerate(((value, mass), (mass, value))):
                assert tuple(a.paths[j]) == min(
                    paths, key=lambda x: (-first[list(x)].sum(), -last[list(x)].sum(), x)
                )


def test_different_positions_and_repeated_phrases():
    docs = [[], ["east"], ["east", "west"], ["east west"], ["east"], ["west"]]
    lang = languages(docs)
    info = inventory(docs)
    for k in (0, 1, 2, 3):
        targets = np.full((1, 3), k, "i")
        (word, literal), size = restrict(
            targets,
            np.eye(len(docs), dtype=bool),
            lang,
            np.ones((3, len(docs)), bool),
            info.flags(),
            info.bits,
        )
        expected = [
            [True] * 6,
            [False, True, True, True, True, False],
            [False, False, True, True, False, False],
            [False, False, False, True, False, False],
        ]
        assert literal[0].tolist() == expected[k]
        assert word.sum() == 3 and np.all(size == info.flags()[:, k].sum())


def test_complete_paths_and_protection_reject_a_lost_hit():
    views = ((), ((0, 1),), ((0, 2),), ((2, 3),), ((2, 4),))
    docs = [[], ["a"], ["a b"], ["a"], ["a c"]]
    shape = np.zeros((len(docs), 6), "i")
    shape[:, 0] = [0, 1, 2, 1, 2]
    r = SimpleNamespace(
        views=views,
        source=docs,
        shape=shape,
        outcome=inventory(docs),
        votes=np.ones((1200, 3), "i"),
    )
    v = dict(
        values=np.repeat(np.array([0, Q // 2, Q // 2, Q // 2, Q], "i")[:, None], 31, 1),
        choices=np.ones((31, 3, 3), "i"),
    )
    d = decision(r, v, 11)
    assert d["choices"].shape == (len(READERS), 3)
    assert d["counts"][0] < d["counts"][1]
    assert d["choices"][2].tolist() == [4, 4, 4]
    hits = np.array([False, True, True, True, True])
    g = grade(d, hits)
    assert g["hit"][-len(BASES) :].all()
    d["choices"][2, :] = 0
    with pytest.raises(ValueError):
        grade(d, hits)
