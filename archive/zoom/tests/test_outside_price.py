import numpy as np
import pytest

from src.outside_price import (
    BASE,
    COUNTS,
    GRID,
    Price,
    contrasts,
    opening,
    payment,
    purchased,
    select,
    tune,
)


@pytest.mark.parametrize("count", COUNTS)
def test_unread(count):
    rng = np.random.default_rng(42)
    prior = rng.normal(size=(20, 8))
    locator = rng.normal(size=(20, 8))
    order = opening(prior, locator)
    ans = rng.normal(size=(20, 8, 5))
    cols, x = purchased(order, count, prior, locator, ans)
    ref = select(cols, x, BASE)
    rows = np.arange(20)[:, None]
    ans[rows, order[:, count:]] = np.nan
    got = purchased(order, count, prior, locator, ans)
    np.testing.assert_array_equal(select(*got, BASE), ref)
    for i, c in enumerate(cols):
        score = prior[i] + 1.5 * ans[i, :, 2] - 0.75 * ans[i, :, 3]
        assert ref[i] == c[score[c].argmax()]
    if count != 8:
        with pytest.raises(ValueError):
            purchased(order, 8, prior, locator, ans)


def test_ties():
    x = np.zeros((3, 8))
    order = opening(x, x)
    assert np.all(order == np.arange(8))
    cols, y = purchased(order, 4, x, x, np.zeros((3, 8, 5)))
    assert np.all(select(cols, y, BASE) == 0)
    assert tune(cols, y, x, x) == BASE
    y[:, 2, 1] = 1
    x[:, 2] = 1
    assert tune(cols, y, x, x) == Price(locator=0.5)
    assert len(set(GRID)) == 105
    with pytest.raises(ValueError):
        payment(np.zeros_like(order), 2)


def test_source_draws():
    v = np.tile(np.arange(10, dtype=float), (6, 1))
    v[2:] *= 2
    z = contrasts(v, [1, 1, 2, 2, 2, 2], 2000)
    np.testing.assert_allclose(z[:, 0], np.arange(10) * 5 / 3)
    np.testing.assert_array_equal(z[:, 1], np.arange(10))
    np.testing.assert_array_equal(z[:, 4], np.arange(10) * 2)
