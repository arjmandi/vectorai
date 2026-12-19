import numpy as np
import pytest

from src.reading_pack import best, fill


@pytest.mark.parametrize("seed", range(200))
def test_exhaustive(seed):
    rng = np.random.default_rng(seed)
    n = 3
    p = seed % 10 + 2
    cap = seed % 50
    c = rng.integers(1, 38, size=(n, p))
    if seed % 3 == 0:
        u = rng.integers(0, 4, size=(n, p)).astype("d") * c
    else:
        u = rng.exponential(size=(n, p))
    z = (np.arange(2**p)[:, None] >> np.arange(p)) % 2
    truth = np.where(z @ c.T <= cap, z @ u.T, 0).max(0)
    for pruning in (False, True):
        a, b = best(u, c, cap, pruning)
        assert np.all((c * a).sum(1) <= cap)
        np.testing.assert_array_equal((c * a).sum(1), b["words"])
        np.testing.assert_allclose((u * a).sum(1), truth, rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(b["value"], truth, rtol=1e-11, atol=1e-12)
    order = rng.random((n, p)).argsort(1)
    straight = fill(order, c, cap, False)
    skip = fill(order, c, cap, True)
    ranked = np.take_along_axis(c, order, axis=1).cumsum(1) <= cap
    assert np.all(straight <= skip)
    np.testing.assert_array_equal(np.take_along_axis(straight, order, axis=1), ranked)
    used = (skip * c).sum(1)
    assert np.all(used <= cap)
    assert np.all(skip | (c > cap - used[:, None]))


@pytest.mark.parametrize("seed", range(11))
def test_price_pruning(seed):
    rng = np.random.default_rng(seed)
    cost = rng.integers(1, 1500, (8, 512))
    x = np.exp(rng.normal(size=cost.shape) * 4)
    _, a = best(x, cost, 1024, True)
    _, b = best(x, cost, 1024, False)
    np.testing.assert_allclose(a["value"], b["value"], rtol=1e-11)
    assert a["transitions"].sum() <= b["transitions"].sum()


def test_bounds():
    c = np.array([[10, 9, 1, 6]])
    u = np.array([[1.0, 0.75, 0.75, 0.9]])
    a, b = best(u, c, 10)
    assert b["value"][0] == pytest.approx(1.65)
    np.testing.assert_array_equal(a, [[0, 0, 1, 1]])
    with pytest.raises(ValueError):
        best(-u, c, 10)
    with pytest.raises(ValueError):
        best(u, c * 0.2, 10)
    with pytest.raises(ValueError):
        best(u, c, -1)
    with pytest.raises(ValueError):
        fill(np.array([[0, 1, 1, 3]]), c, 10)
