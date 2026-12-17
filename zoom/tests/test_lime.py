from collections import Counter
from itertools import combinations_with_replacement
from math import lcm

import numpy as np
import pytest

from src.lime import NAMES, Study, atoms, bag, distinct
from src.olive import decisions


def words(k, n):
    return [t for j in range(1, k + 1) for t in combinations_with_replacement(range(n), j)]


@pytest.mark.parametrize("seed", range(125))
def test_laws(seed):
    rng = np.random.default_rng(seed)
    k = 1 + seed % 5
    support = words(k, 3)
    law = Counter({(): seed % 3})
    for j in rng.integers(len(support), size=10):
        law[support[j]] += 1
    a = support[rng.integers(len(support))]
    test = Study.make(k, a, law)
    results = test.audit()
    answer = list(test.totals()[0][1:])
    answer[len(a) - 1] -= law[a]
    sign, _ = decisions(len(a), law[a], tuple(answer))
    for j, (level, (value, x)) in enumerate(zip(NAMES, results, strict=True)):
        if j == 1:
            if sign[-1] == 1:
                assert value < test.own()
            if sign[-1] == 0:
                assert value <= test.own()
        y = Study.make(k, a, test.completion(level))
        menu = words(k, 4)
        assert max(y.direct(r) for r in menu if r != a) == value
        if j < 3:
            assert y.worst("all")[0] == value
        assert x != a and len(x) <= k
        assert test.unit == lcm(*range(1, 2 * k + 1))


@pytest.mark.parametrize("k", (1, 2, 3, 7, 30))
def test_all_empty(k):
    s = Study.make(k, (0, 1) if k >= 2 else (0,), {(): 3})
    assert s.own() == 0
    assert all(value == 0 for value, _ in s.audit())


@pytest.mark.parametrize("k", range(1, 9))
def test_repeated_types_prefix(k):
    prop = (0,) * k
    s = Study.make(k, prop, {prop: 2})
    assert atoms(prop) == tuple((0, j + 1) for j in range(k))
    assert len(set(atoms(prop))) == k
    value, b = s.best_known(k)
    assert b != prop and value == s.direct(b) and value == 2 * s.unit * (k - 1) // k
    assert all(hi < s.own() for hi, _ in s.audit())
    assert len(list(distinct(k, k))) == sum(b + 1 for b in range(1, k + 1)) - 1


def test_two_words_better_than_singletons():
    s = Study.make(2, (0, 1), {(0,): 1, (1,): 1})
    assert s.own() == 16 and s.unit == 12
    assert s.worst("all")[0] == 12
    assert s.worst("covered")[0] == 12
    assert s.worst("mean")[0] == 24
    assert s.worst("overlap")[0] == 24
    assert s.audit()


def test_nearest_distinct_cannot_skip_a_copy():
    s = Study.make(3, (0, 0), {(0, 0, 0): 5})
    value, row = s.best_known(2)
    assert value == s.direct((0, 1)) < s.own()
    assert row.count(0) == 1


def test_ties_and_budget():
    s = Study.make(1, (1,), {(0,): 1, (1,): 1, (): 1})
    assert all(hi == s.own() for hi, _ in s.audit())
    assert bag([5, 0, 5]) == (0, 5, 5)
    with pytest.raises(ValueError):
        s.marginal("other")
    with pytest.raises(ValueError):
        s.worst("unknown")
    with pytest.raises(ValueError):
        s.direct(())


@pytest.mark.parametrize(
    "k,a,p",
    [
        (0, (1,), {(): 1}),
        (2, (), {(): 1}),
        (2, (0,), {}),
        (2, (0,), {(): 0}),
        (2, (0,), {(0, 0, 0): 1}),
        (2, (-1,), {(): 1}),
        (2, (1,), {(): -1}),
        (2, (0,), {(): 1.5}),
    ],
)
def test_bad_input(k, a, p):
    with pytest.raises(ValueError):
        Study.make(k, a, p)
