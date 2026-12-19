from itertools import permutations, product

import numpy as np
import pytest

from src.viewplan import DENOMINATOR, SCALE, certificate, decide, mass, regret, tolerance


def brute(lo, hi, cuts):
    x = np.array(list(product(*zip(lo, hi, strict=True))))
    orders = np.array(list(permutations(range(len(lo)))))
    optimum = np.sort(x, axis=1)[:, ::-1].cumsum(1)
    worst = np.zeros(len(orders))
    for k in cuts:
        selected = sum(x[:, orders[:, j]] for j in range(k))
        loss = (optimum[:, k - 1, None] - selected) / x.sum(1, keepdims=True)
        worst = np.maximum(worst, loss.max(0))
    return orders, worst


@pytest.mark.parametrize("seed", range(140))
def test_every_corner_and_order(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 6
    lo = rng.integers(0, 21, n)
    lo[0] += 1
    hi = lo + rng.integers(0, 31, n)
    cuts = rng.choice(np.arange(1, n + 1), 1 + seed % n, replace=False)
    orders, losses = brute(lo, hi, cuts)
    best = losses.min()
    hint = rng.integers(-15, 15, n)
    for r in {
        0.0,
        1.0,
        tolerance(best),
        tolerance(min(1, best + 1 / DENOMINATOR)),
        tolerance(rng.random()),
    }:
        found = decide([lo], [hi], [hint], cuts, r)
        assert found.status[0] == int(best <= r)
        if found.status[0]:
            picked = np.where((orders == found.order[0]).all(1))[0]
            assert len(picked) == 1 and losses[picked[0]] <= r
            assert np.all(certificate([lo], [hi], found.order, cuts, r) >= 0)
        else:
            assert np.all(found.order == -1)
        direct = decide([lo], [hi], [hint], cuts, r, direct=True)
        if direct.status[0] == 1:
            assert found.status[0] == 1
            np.testing.assert_array_equal(found.order[0], np.argsort(-hint, kind="stable"))
        else:
            assert direct.status[0] == -1


def test_independent_minima_do_not_nest():
    lo, hi = [[12, 9, 17]], [[47, 45, 32]]
    a = decide(lo, hi, lo, [1], 7 / 16)
    b = decide(lo, hi, lo, [2], 7 / 16)
    c = decide(lo, hi, lo, [1, 2], 7 / 16)
    assert a.status[0] == b.status[0] == 1 and c.status[0] == 0
    assert a.order[0, 0] == 2 and b.order[0, -1] == 2
    assert np.all(c.order == -1)
    assert decide(lo, hi, lo, [1, 2], 7 / 16, states=1).status[0] == -1


@pytest.mark.parametrize("n", [1, 2, 7, 16, 24, 32, 63])
def test_exact_check_with_large_integers(n):
    rng = np.random.default_rng(n + 700)
    lower = rng.integers(1, SCALE, (100, n))
    h = rng.integers(lower, SCALE + 1)
    x = rng.integers(lower, h + 1)
    cuts = sorted({1, n // 2 + 1, n})
    for r in [0.0, tolerance(0.01), 0.125, 0.25, 0.5, 1.0]:
        got = decide(lower, h, (h + lower) / 2, cuts, r, states=80)
        ok = got.status == 1
        if ok.any():
            assert np.all(certificate(lower[ok], h[ok], got.order[ok], cuts, r) >= 0)
            assert np.all(regret(x[ok], got.order[ok], cuts) <= r)
        assert not np.any((got.status != 1) & (r == 1))
        assert np.all(got.visited <= 80)


def test_dyadic():
    with pytest.raises(ValueError):
        mass([np.inf])
    assert np.all(mass([-1e6, 0, 1e6]) == [1, SCALE // 2, SCALE])
    assert tolerance(0.01) <= 0.01
    with pytest.raises(ValueError):
        certificate([[3, 4]], [[6, 7]], [[0, 1]], [1], 0.01)


@pytest.mark.parametrize(
    "arg,val",
    [
        ("lo", [[0, 0]]),
        ("lo", [[-1, 0]]),
        ("hi", [[1, 1]]),
        ("hi", [[3, np.nan]]),
        ("priority", [[4, np.inf]]),
        ("hi", [[3]]),
        ("lo", [2, 3]),
        ("priority", [[1]]),
        ("states", 0),
        ("cuts", []),
        ("cuts", [0]),
        ("cuts", [3]),
        ("cuts", [64]),
        ("r", 1.01),
        ("r", np.nan),
    ],
)
def test_errors(arg, val):
    x = dict(lo=[[1, 2]], hi=[[2, 3]], priority=[[0, 1]], cuts=[1, 2], r=0.25)
    x[arg] = val
    with pytest.raises(ValueError):
        decide(**x)


def test_equal_endpoints_and_ties_at_zero():
    a = decide([[5, 5, 5, 3]], [[5, 5, 6, 3]], [[1, 3, 2, 4]], [1, 2, 3], 0)
    assert a.status[0] == 1 and a.order[0, 0] == 2
    assert decide([[5, 5, 5, 3]], [[7, 5, 6, 3]], [[1, 3, 2, 4]], [1, 2, 3], 0).status[0] == 0
