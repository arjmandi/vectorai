"""Independent brute-force subset enumeration and keyed comparison tests."""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from src.role_eval import agreement, ceiling, compare, fractional, measures, uncertainty
from src.role_math import degree, explicit


@pytest.mark.parametrize("seed", range(12))
def test_charge(seed):
    rng = np.random.default_rng(seed)
    word = rng.integers(1, 25, (5, 8))
    count = rng.integers(1, 5, 5)
    hit = rng.integers(0, (1 << count)[:, None], word.shape).astype("u1")
    credit = rng.random(word.shape)
    caps = (0, 1, 6, 13, 35, 200)
    levels = ceiling(hit, word, count, caps)
    masks = np.array(list(itertools.product([False, True], repeat=word.shape[1])))
    spent = masks @ word.T
    reward = masks @ credit.T
    found = np.bitwise_count(np.bitwise_or.reduce(hit[None, :, :] * masks[:, None, :], axis=2))
    for j, c in enumerate(caps):
        allowed = spent <= c
        assert np.array_equal((found * allowed).max(0), levels[:, j])
        bound = fractional(credit, word, c)
        assert np.all(bound + 1e-12 >= (reward * allowed).max(0))
        assert np.all(bound <= credit.sum(1) + 1e-12)


def test_dual():
    word = np.array([[6, 7, 3, 5]])
    value = np.array([[12, 21, 3, 25]])
    assert fractional(value, word, 9)[0] == 37


def test_measure():
    title = np.array([35, 36, 37, 35, 36])
    use = np.array([True, False, True, True, True])
    x = np.array([1.0, 0.0, 1.0, 0.0, 0.0])
    summary, panel = measures(title, use, dict(a=x))
    assert summary["a"] == pytest.approx(1 / 3)
    assert summary["pool_a"] == 0.5
    assert summary["works"] == 2
    assert panel[0]["n"] == 3
    assert panel[1]["a"] == 0
    y = [dict(t, a=t["a"] - 0.25) for t in panel]
    (out,) = compare([("left", "right", "a")], dict(left=panel, right=y))
    assert out["lower"] == out["upper"] == 0.25
    with pytest.raises(ValueError):
        compare([("left", "right", "a")], dict(left=panel, right=y[::-1]))
    y[0]["n"] += 1
    with pytest.raises(ValueError):
        compare([("left", "right", "a")], dict(left=panel, right=y))


def test_numeric():
    x = np.random.default_rng(998).random((3, 7, 4))
    z = np.array([explicit(t) for t in x])
    solver = SimpleNamespace(population=lambda w, keys: (None, None, z))
    p = SimpleNamespace(solver=solver, w=x, z=np.stack([degree(t) for t in z]))
    v = agreement(p, np.zeros((3, 4)))
    assert v["entries"] == 48 and v["relmax"] < 1e-13


def test_boot():
    a, b = uncertainty([[1, -1, 2], [-1, 1, -2]], 2)
    assert a["lower"] == pytest.approx(-b["upper"])
    assert a["positive"] == 2 and b["negative"] == 2
    with pytest.raises(ValueError):
        uncertainty([[1, 2], [3, 4]], 1)
    with pytest.raises(ValueError):
        uncertainty([[np.nan, 2]], 1)
