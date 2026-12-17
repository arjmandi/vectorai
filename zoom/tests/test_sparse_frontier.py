import numpy as np
import pytest

from src.guten_price import frontier
from src.sparse_frontier import Hull, vertices


def test_equal_cost_and_collinearity():
    x = [0, 0, 9, 10, 20, 20, 30, 40]
    y = [12, 10, 11, 15, 18, 18, 18, 19]
    assert vertices(x, y) == [0, 4, 7]
    h = Hull(np.tile(x, (5, 1)), np.tile(y, (5, 1)))
    r = h.pay([0, 12, 15, 19, 20])
    assert np.allclose(r.value[:4], [0, 0, 10, 40])
    assert np.isnan(r.value[4])
    v = h.earn([-1, 0, 10, 30, 50])
    assert np.isnan(v.value[0])
    assert np.allclose(v.value[1:], [12, 15, 18.5, 19])
    assert v.endpoint(list("abcdefgh"), h.x, h.y, 3)["first"] == "e"


@pytest.mark.parametrize("k", (1, 2, 7, 30, 72))
def test_lp_equivalence(k):
    rng = np.random.default_rng(625 + k)
    n = 300
    x = rng.integers(0, 30, size=(n, k))
    y = rng.integers(0, 50, size=(n, k))
    hull = Hull(x, y)
    price = x.min(1) + rng.random(n) * 30
    quality = y.max(1) - rng.random(n) * 50
    result = hull.earn(price)
    expected = frontier(x, y, price)
    np.testing.assert_allclose(result.value, expected[0], rtol=1.0e-14, atol=1.0e-12)
    expense = hull.pay(quality)
    best = frontier(50 - y, -x, 50 - quality)
    np.testing.assert_allclose(expense.value, -best[0], rtol=1.0e-14, atol=1.0e-12)
    for i in range(10):
        plan = expense.endpoint(list(range(k)), x, y, j=i)
        assert plan["hits"] >= quality[i] - 1.0e-10
        assert np.isclose(expense.value[i], plan["tokens"])


def test_one_choice_and_rejection():
    q = Hull([[1]], [[8]])
    assert np.isnan(q.earn([0]).value[0])
    assert q.pay([7]).value[0] == 1
    for v in ([[1.5]], [[np.inf]], [[-1]]):
        with pytest.raises(ValueError):
            Hull(v, [[2]])
