from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from src.dice import exact, slow
from src.duel import available, collect, plans
from src.native import extension


def exhaustive():
    r, c = np.triu_indices(3)
    all_w = []
    for t in product(range(3), repeat=len(r)):
        if not any(t):
            continue
        w = np.zeros((3, 3), dtype=np.int32)
        w[r, c - r] = t
        all_w.append(w)
    return np.vstack(all_w), np.arange(0, 3 * len(all_w) + 1, 3)


def test_all_ternary_inputs():
    w, p = exhaustive()
    x, _ = exact(w, p)
    assert len(x) == 728 and (x[:, 2] > 1).any()
    for model in plans(3).values():
        scores, c, _ = available(w, p, model)
        assert np.all(scores[:, 2] >= x[:, 2])
        for cheap in (True, False):
            a, d = collect(w, p, model, cheap)
            assert d["repair"] >= np.sum(x[:, 2] > 1)
            assert np.array_equal(a, x[:, :2])


@pytest.mark.parametrize("k", [1, 2, 7, 30, 31, 32, 55, 128, 512])
def test_one_unit_exact(k):
    w = np.zeros((2 * k + 3, k), np.int32)
    w[0, k - 1] = 12000000
    w[-k, k - 1] = 12000001
    p = np.array([0, len(w)])
    bank = plans(k)
    for name in ("coverage", "adi_1", "dense"):
        a, _ = collect(w, p, bank[name])
        assert tuple(a[0]) == (len(w) - k, len(w))
    w[-k, k - 1] -= 1
    for name in ("adi_1", "dense"):
        a, d = collect(w, p, bank[name])
        assert tuple(a[0]) == (0, k)
        assert d["repair"] == 1


@pytest.mark.parametrize("seed", range(16))
def test_larger_multisegment(seed):
    rng = np.random.default_rng(seed)
    n, k = rng.integers(3, 19, 2).tolist()
    p = np.array([0, n, n * 2, n * 3])
    w = rng.integers(1, 30000, size=(3 * n, k), dtype=np.int32)
    w[(np.arange(len(w)) % n)[:, None] + np.arange(k) >= n] = 0
    w[0, 0] = 12000000
    best = np.array([slow(w[i : i + n])[:2] for i in p[:-1]])
    for model in plans(k).values():
        answer, d = collect(w, p, model, True)
        np.testing.assert_array_equal(answer, best)
        assert d["shortcut"] >= 1


def test_recheck_ratios():
    w, p = exhaustive()
    m = plans(3)["adi_2"]
    a = m.ratio.copy()
    a[0, 1] += 1
    with pytest.raises(ValueError):
        collect(w, p, replace(m, ratio=a))


def test_guard():
    core = extension("duel")
    p = np.array([0, 8])
    w = np.zeros((8, 5), np.int32)
    w[0, 0] = 4
    w[7, 0] = 1
    assert not core.shortcut(w, p)[0, 2]
    w[0, 0] += 1
    assert core.shortcut(w, p)[0, 2]
    w[7, 2] = 1
    with pytest.raises(ValueError):
        core.shortcut(w, p)
    with pytest.raises(ValueError):
        core.counts(w, p, np.array([[0, 7, 2]], "i"))
    with pytest.raises(ValueError):
        core.compact(np.array([[4]], "i8"), np.array([[0, 1, 2]], "i"))


def test_shared_repair_counts():
    rng = np.random.default_rng(5916)
    w = rng.integers(0, 200, (140, 61), dtype=np.int32)
    w[np.arange(140)[:, None] + np.arange(61) >= 140] = 0
    p = np.array([0, len(w)])
    candidates = np.array([(0, j, 1 + j % 31) for j in range(0, 100)], dtype=np.int32)
    core = extension("duel")
    C, cost = core.counts(w, p, candidates)
    direct = [core.counts(w, p, v[None]) for v in candidates]
    np.testing.assert_array_equal(C, np.vstack([r[0] for r in direct]))
    assert cost < sum(r[1] for r in direct)
