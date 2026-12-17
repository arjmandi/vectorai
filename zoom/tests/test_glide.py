from types import SimpleNamespace

import numpy as np
import pytest

from src.glide import choices, decode, encode, field, optimize, prices, route, shared, upper


def toy(seed):
    rng = np.random.default_rng(seed)
    q = 40
    w = np.repeat(np.eye(4), 10, axis=1) / 10.0
    p = SimpleNamespace(q=q, weights=w, books=len(w))
    d = rng.integers(1, 402, size=q)
    k = [24, 48, 96, 192, 1000]
    words = np.minimum(d[:, None], k)
    return p, dict(
        words=words,
        terminal=(words == d[:, None]).astype(int),
        gap=rng.integers(0, 8, size=(q, 5)) / 2.0,
        top=rng.integers(0, 2, size=(q, 5)).astype(float),
    )


@pytest.mark.parametrize("seed", range(8))
def test_grid(seed):
    p, d = toy(seed)
    gates = (0.0, 1.0, 2.0, np.inf)
    v = field(p, d, gates)
    direct = np.array([prices(p, d, np.array(gates)[c]) for c in choices(gates)])
    np.testing.assert_allclose(v, direct, atol=1e-11)
    assert shared(choices(gates), gates).sum() == (len(gates) - 1) * 4 + 1
    a, b = optimize(p, d, gates)
    assert a["words"] >= b["words"]
    assert a["gates"] == encode(decode(a["gates"]))


def test_end():
    p, d = toy(4)
    a, b, c = route(d, np.full(4, np.inf))
    np.testing.assert_array_equal(a, d["terminal"].argmax(1))
    assert np.all(b == 4) and np.all(c == 0)
    s, t, u = route(d, np.zeros(4))
    assert np.all(s == 0)
    assert np.array_equal(t, np.where(d["terminal"][:, 0], 4, 0))
    assert np.array_equal(u, 1 - d["terminal"][:, 0])


def test_hull():
    x = np.tile([1, 1, 3, 4, 5], (4, 1))
    y = np.tile([0.1, 0.2, 0.3, 0.2, 0.8], (4, 1))
    np.testing.assert_allclose(upper(x, y, np.array([1.0, 2.0, 3.0, 5.0])), [0.2, 0.35, 0.5, 0.8])
