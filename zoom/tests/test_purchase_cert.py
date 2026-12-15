from itertools import product

import numpy as np
import pytest

from src.purchase_cert import certify, conflicts, fill


def simple(p, c, budget):
    out = np.zeros(len(c), bool)
    for i in sorted(range(len(c)), key=lambda i: (-p[i], i)):
        if c[i] <= budget:
            out[i] = True
            budget -= c[i]
    return out


@pytest.mark.parametrize("seed", range(200))
def test_every_priority_tie_and_endpoint(seed):
    g = np.random.default_rng(seed)
    n = 2 + seed % 5
    # This exhaustive finite grid includes endpoints, ties, intermediate orders
    # and skipped items with nonuniform fees.
    lo = g.integers(-2, 3, n)
    hi = lo + g.integers(0, 3, n)
    costs = g.integers(1, 9, n)
    cap = int(g.integers(costs.sum() + 4))
    center = 0.5 * (lo + hi)
    paid = fill(center, costs, cap)
    np.testing.assert_array_equal(paid, simple(center, costs, cap))
    bad = conflicts(lo, hi, costs, cap, paid)
    alt = fill(np.where(paid, lo, hi), costs, cap)
    assert bad.any() == (alt != paid).any()
    varied = False
    for p in product(*(range(k, j + 1) for k, j in zip(lo, hi, strict=True))):
        other = simple(p, costs, cap)
        varied |= (other != paid).any()
    assert varied == bad.any()


@pytest.mark.parametrize("seed", range(160))
def test_issue_only_affected_rows(seed):
    g = np.random.default_rng(seed)
    n = seed % 25 + 1
    m = seed % 5 + 1
    x = g.integers(0, 24, (n, m))
    spread = g.integers(0, 8, (n, m))
    lo = x - spread
    hi = x + spread
    cost = g.integers(1, 11, (n, m))
    warm = g.normal(size=(n, m)) * 100
    cap = int(g.integers(cost.sum() + 1))
    seen = np.zeros(n, int)

    def exact(ids):
        seen[ids] += 1
        return x[ids]

    answer = certify(warm, lo, hi, cost, cap, exact)
    truth = simple(x.ravel(), cost.ravel(), cap)
    np.testing.assert_array_equal(answer.paid.ravel(), truth)
    np.testing.assert_array_equal(seen, answer.opened)
    assert answer.rounds <= n


def test_rejected_crossing_can_be_irrelevant_due_to_cost():
    cost = np.array([5, 4, 1])
    hi = np.array([5.0, 4.0, 3.0])
    lo = np.array([4.1, 3.0, 0.0])
    paid = fill(lo, cost, 6)
    np.testing.assert_array_equal(paid, [True, False, True])
    assert not conflicts(lo, hi, cost, 6, paid).any()


def test_crossing_across_unrelated_receipts():
    price = np.ones((5, 1), int)
    lo = np.array([[10.0], [7.0], [6.0], [6.5], [1.0]])
    hi = lo + 2
    done = certify(lo, lo, hi, price, 3, lambda i: hi[i])
    assert not (done.opened[0] or done.opened[-1])
    np.testing.assert_array_equal(done.paid[:, 0], [True, True, False, True, False])
    with pytest.raises(ArithmeticError):
        certify(lo, lo, hi, price, 3, lambda i: hi[i] + 0.1)


def test_validate():
    with pytest.raises(ValueError):
        fill([3, 5], [1, 0], 1)
    with pytest.raises(ValueError):
        fill([3], [2], True)
    with pytest.raises(ValueError):
        conflicts([1], [0], [1], 1, [True])
    with pytest.raises(ValueError):
        conflicts([0], [1], [2], 1, [True])
    with pytest.raises(ValueError):
        conflicts([0], [1], [2], 2, [1])
    with pytest.raises(ValueError):
        certify([[1]], [[2]], [[3]], [1], 1, lambda i: 2)
