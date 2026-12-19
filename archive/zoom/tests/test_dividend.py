from itertools import product

import numpy as np
import pytest

from src.dividend import Context, One, address, loss, risk, selective, valid


def synthetic(n=23):
    rng = np.random.default_rng(9071)
    head = rng.normal(size=(n, 8, 6))
    head[:, :, 0] = rng.integers(0, 20, size=(n, 8))
    head[:, :, 1] = head[:, :, 0] + rng.integers(1, 10, size=(n, 8))
    inputs = dict(
        head=head,
        prior=rng.normal(size=(n, 8)),
        lengths=np.full((n, 8), 50),
        initial=np.full((n, 8), 22),
        last=np.full((n, 8), 18),
        question=np.full(n, 10),
        lead=np.full(n, 11),
    )
    return inputs, Context.make(inputs, rng.normal(size=(n, 8, 16)), rng.normal(size=(n, 8, 75)))


def test_one_quote_only():
    y, c = synthetic()
    n = len(y["lead"])
    i = np.arange(n)
    j = i % 8
    q = y["head"][i, j]
    store = One(y["lengths"], lambda a, b: y["head"][a, b])
    x = c.inputs(i, j, store(i, j))
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(x, c.inputs(i, j, q))
    for k in (0, 5, 11):
        np.testing.assert_array_equal(
            x[k : k + 1], c.inputs(i[k : k + 1], j[k : k + 1], q[k : k + 1])
        )
    with pytest.raises(ValueError):
        store(i, j)
    with pytest.raises(ValueError):
        c.inputs(i, j, y["head"])
    for a, b in ((-1, 2), (4, 4), (1.5, 4), (18, 51), (2, 33)):
        faulty = q.copy()
        faulty[1, :2] = a, b
        with pytest.raises(ValueError):
            valid(faulty, y["lengths"][i, j])
    store.audit(j, np.zeros(n, int), 2 * j)
    with pytest.raises(ValueError):
        store.audit(j, np.ones(n, int), 2 * j)


def test_outside_price_exact():
    rng = np.random.default_rng(623211)
    n = 123
    mat = rng.random((n, 8))
    mat /= mat.sum(1, keepdims=True)
    j0 = rng.integers(0, 8, n)
    for label in ("probability", "locator"):
        j = address(mat, j0, label)
        for u, v in product((0, 2, 8), (0, 8, 32)):
            w = 1.0 + u * (np.arange(8) >= 3) + v * (rng.random((n, 8)) < 0.5)
            q = rng.random(n)
            value = risk(mat, w, j, q)
            for price in (-1, 0.0, 0.5, 1.0, 2.0, 5.0, 12.0, 32.0, value[3]):
                calls = []

                def predict(a, b, j=j, calls=calls, q=q):
                    np.testing.assert_array_equal(j[a], b)
                    calls.extend(a)
                    return q[a]

                decision, observed = selective(mat, w, j, price, predict)
                np.testing.assert_array_equal(calls, observed)
                np.testing.assert_array_equal(decision > price, value > price)
                assert set(np.flatnonzero(value <= price)) <= set(calls)


def test_signed_forecasts():
    v = {
        "gain": np.array([0.15, 0.85]),
        "harm": np.array([0.26, 0.14]),
        "short": np.array([0.23, 0.9]),
    }
    np.testing.assert_allclose(loss(v, "net"), [0, 0.71])
    np.testing.assert_allclose(loss(v, "hybrid"), [0.075, 0.78])
    with pytest.raises(ValueError):
        loss(v, "unknown")
    with pytest.raises(ValueError):
        loss(dict(v, gain=np.array([0.1, np.inf])), "gain")
