from itertools import product

import numpy as np
import pytest

from src.scope import Scope, cues


def groups(x):
    a = np.flatnonzero(x)
    return [len(u) for u in np.split(a, np.flatnonzero(np.diff(a) > 1) + 1) if len(u)]


def test_words():
    row = "She didn't fail. Only Ada applied before June.".split()
    assert np.flatnonzero(cues(row)).tolist() == [3]
    assert np.flatnonzero(cues(row, True)).tolist() == [1, 3, 6]
    c = Scope.from_cues(cues(row), [3, 5])
    assert c.omitted([4]) > 0
    assert not c.omitted([2, 3, 4])
    assert not c.omitted([0, 2])
    s = Scope.from_cues(cues(row, True), [3, 5], shoulders=1)
    assert s.omitted([0, 1, 2, 3, 4, 5, 6]) > 0
    assert not s.omitted([3, 4, 5, 6, 7])
    with pytest.raises(ValueError):
        Scope.from_cues(cues(row), [3])
    with pytest.raises(ValueError):
        Scope.from_cues(cues(row), [8], -1)
    with pytest.raises(ValueError):
        c.select(np.ones(8), np.zeros(7), 6, 1, 1, 12, 0, [4])


@pytest.mark.parametrize("seed", range(77))
def test_penalty_recovers_constrained_optimum(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 9
    scope = Scope(rng.random(n - 1) < 0.23, rng.random(n - 1) < 0.26)
    u, g = rng.normal(size=n), rng.normal(size=n - 1)
    offset = float(rng.uniform(0.25, 10))
    fee = rng.uniform(0, 1)
    cap = int(rng.integers(1, n + 1))
    least = 1 + seed % 3
    runs = int(rng.integers(1, 4))
    feasible = []
    for x in product((False, True), repeat=n):
        if sum(x) > cap:
            continue
        r = groups(x)
        if len(r) > runs or min(r, default=n + 1) < least:
            continue
        ids = np.flatnonzero(x)
        if scope.omitted(ids):
            continue
        reward = np.asarray(x) @ u + np.logical_and(x[1:], x[:-1]) @ g - fee * len(r)
        feasible.append((ids, reward / (offset + len(ids))))
    req = feasible[rng.integers(len(feasible))][0].tolist()
    optimum = max(v for ids, v in feasible if set(req) <= set(ids))
    for mode in [0, 1, 2]:
        selected, value, *_ = scope.select(u, g, cap, runs, least, offset, fee, req, mode)
        assert set(req) <= set(selected)
        assert value == pytest.approx(optimum, abs=1.0e-9)
        assert not scope.omitted(selected)


@pytest.mark.parametrize("seed", range(28))
def test_sentence_trigger(seed):
    rng = np.random.default_rng(seed)
    sx = [3, 5, 1, 2]
    marks = rng.random(sum(sx)) < 0.32
    scope = Scope.from_cues(marks, sx)
    sid = np.repeat(np.arange(len(sx)), sx)
    for _ in range(80):
        choose = rng.random(len(marks)) < 0.51
        good = True
        for i in np.flatnonzero(choose):
            for j in np.flatnonzero(marks & (sid == sid[i])):
                good &= bool(choose[min(i, j) : max(i, j) + 1].all())
        assert (scope.omitted(np.flatnonzero(choose)) == 0) == good
