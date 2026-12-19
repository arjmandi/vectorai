import numpy as np
import pytest

from src.queue_swap import (
    ARMS,
    DIRECT,
    GAPS,
    ORIGINAL,
    PANELS,
    PURE,
    cosine,
    order,
    recipe,
    select,
)


def test_order():
    assert len(ARMS) == len(set(ARMS)) == 22 and len(ORIGINAL) == 10
    for p in PANELS:
        assert set(order(p, 1)) == set(ARMS)
        assert tuple(reversed(order(p, 1))) == order(p, 2)
    for k in DIRECT:
        z = recipe(k)
        assert z.category != "field" or (
            z.trained and z.spatial in ("single", "box") and z.proposal in ("step", "none")
        )
    assert all(recipe(k).trained for k in PURE)
    assert all(recipe(k).category == "direct" for k in GAPS)
    with pytest.raises(ValueError):
        recipe("other")


def test_ties():
    x = np.array(
        [[0, 1, 1, 3, 3, 3, 3, 3], [1, 1, 1, 1, 1, 1, 1, 1], [9, 9, 7, 5, 5, 5, 5, 5]], "d"
    )
    a, b, u = select(x)
    assert list(u) == [5, 1, 2]
    assert list(b) == [3, 4, 5, 6, 7, 0, 0, 1]
    assert list(a) == [0] * 5 + [1] + [2] * 2


def test_cosine():
    rng = np.random.default_rng(482)
    q = rng.normal(size=(11, 384))
    d = rng.normal(size=(11, 8, 384))
    d[:, 3] = 3 * q
    d[:, 2] = -q
    a = cosine(q, d)
    assert np.allclose(a[:, 3], 1) and np.allclose(a[:, 2], -1)
    with pytest.raises(ValueError):
        cosine(q * 0, d)
