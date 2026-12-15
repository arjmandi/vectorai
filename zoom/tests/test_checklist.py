from itertools import product

import numpy as np
import pytest

from src.checklist import bounds, check, reveal_order, simulate
from src.viewplan import decide, mass, regret, tolerance


def example(seed, n=12):
    rng = np.random.default_rng(seed)
    q = 20
    anchor = rng.normal(-1, 1.8, (q, n))
    truth = anchor + rng.normal(size=(q, n))
    lo = truth - rng.random((q, n)) * 1.6
    hi = truth + rng.random((q, n)) * 1.6
    return anchor, lo, hi, truth


@pytest.mark.parametrize(
    "seed,kind,r",
    list(product(range(5), ["upper", "priority", "width", "swing"], [0, 0.01, 0.05, 0.25])),
)
def test_exact_first_success(seed, kind, r):
    n = 10
    d = example(seed, n)
    cuts = [1, 3, 5, 8]
    cap = [np.inf, 0.25, 0.5, 1, 2][seed]
    a, loss = simulate(d, cuts, cap, r, kind)
    assert (loss <= r).all() and (a.fallback == 0).all()
    assert np.all(a.attempts == a.paid.sum(1) + 1)
    direct, _ = simulate(d, cuts, cap, r, kind, True)
    assert np.all(a.attempts <= direct.attempts)
    lo, hi, p = bounds(*d[:3], cap)
    path = reveal_order(lo, hi, p, cuts, kind)
    actual = mass(np.clip(d[-1], d[0] - cap, d[0] + cap))
    paid = np.take_along_axis(a.paid, path, 1)
    assert np.all(paid == (np.arange(n) < paid.sum(1, keepdims=True)))
    need = paid.sum(1) > 0
    if need.any():
        prev = a.paid.copy()
        prev[np.arange(len(prev)), path[np.arange(len(prev)), paid.sum(1) - 1]] = False
        earlier = decide(
            np.where(prev, actual, lo)[need],
            np.where(prev, actual, hi)[need],
            np.where(prev, actual, p)[need],
            cuts,
            tolerance(r),
        )
        assert np.all(earlier.status == 0)
    assert np.all(regret(actual, a.order, cuts).max(1) == loss)


def test_sealed_input_and_invisible_observations():
    d = example(160, 20)
    lo, hi, prior = bounds(*d[:3], np.inf)
    actual = mass(d[-1])
    called = np.zeros_like(lo, bool)

    def read(rows, cols):
        assert len(set(rows)) == len(rows)
        assert not called[rows, cols].any()
        called[rows, cols] = True
        return actual[rows, cols]

    a = check(lo, hi, prior, [1, 5, 8], 0.12, read)
    assert np.array_equal(a.paid, called)
    assert called.any() and (~called).any()
    # Change every value that was not paid for. Neither decision nor cost may change.
    for modified in (lo, hi):
        b = check(
            lo,
            hi,
            prior,
            [1, 5, 8],
            0.12,
            lambda i, j, modified=modified: np.where(called[i, j], actual[i, j], modified[i, j]),
        )
        assert np.array_equal(a.paid, b.paid) and np.array_equal(a.order, b.order)


@pytest.mark.parametrize("r", [0, 0.01, 0.025, 0.05, 0.1, 0.2])
def test_constant_returns(r):
    d = example(20)
    got, loss = simulate(d, [1, 3, 5, 8], 0, r)
    assert not got.paid.any() and not loss.any()


def test_refuse_bad_signal():
    lo = np.array([[1, 1]])
    with pytest.raises(ValueError):
        check(lo, 5 * lo, 3 * lo, [1], 0, lambda i, j: np.array([12]))


@pytest.mark.parametrize("seed,kind", list(product(range(12), ["dynamic", "challenge"])))
def test_observation_driven_schedule(seed, kind):
    d = example(seed, 10)
    r = 0.01 * (seed % 5)
    full, loss = simulate(d, [1, 3, 5, 8], np.inf, r, kind)
    direct, _ = simulate(d, [1, 3, 5, 8], np.inf, r, kind, True)
    assert np.all(loss <= r)
    assert np.all(full.attempts <= direct.attempts)
    assert not full.fallback.any()
    changed = np.where(full.paid, d[3], d[2])
    rerun, loss = simulate((*d[:3], changed), [1, 3, 5, 8], np.inf, r, kind)
    assert np.all(rerun.order == full.order) and np.all(rerun.paid == full.paid)
    assert np.all(loss <= r)
