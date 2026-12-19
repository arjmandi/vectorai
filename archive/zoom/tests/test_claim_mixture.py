from itertools import product

import numpy as np
import pytest

from src.claim_mixture import Menu, render
from src.claim_sheet import Topics


@pytest.mark.parametrize("seed", range(140))
def test_menu_prefix_and_continuum(seed):
    rng = np.random.default_rng(seed + 117)
    n = 2 + seed % 9
    d = int(rng.integers(1, 8))
    p = rng.random((n, d)) * 0.7
    q = p + rng.random((n, d)) * (1 - p)
    if seed % 3 == 0:
        q = p
    if seed % 7 == 0:
        p[::2] = 0
    if seed % 11 == 0:
        p[:] = 0
    if seed % 13 == 0:
        p *= 1.0e-9
    c = rng.integers(1, 10, n)
    w = rng.integers(0, 7, d) * 0.15
    a = Topics(p, q, c)
    b = Menu(p, q, w)
    h = np.array(list(product([False, True], repeat=n)))
    values = a.value(h, w)
    price = h @ c
    ix = rng.permutation(n)
    v = b.prefix(ix)
    m = np.argsort(ix)[None, :] < np.arange(n + 1)[:, None]
    np.testing.assert_allclose(v, a.value(m, w), atol=2.0e-11, rtol=1.0e-11)
    assert np.all(v[1:] >= v[:-1])
    for steps in (0, 25):
        proof = b.releases(c, steps=steps, tol=1.0e-9)
        assert np.min(h @ proof.credit - values) >= -1.0e-10
        for t in np.r_[proof.rates, 0.0, 0.05, proof.witness, 10]:
            chosen = np.zeros(n, bool)
            chosen[proof.choose(t)] = True
            floor = a.value(chosen, w) - t * (chosen @ c)
            assert np.max(values - t * price) - floor <= proof.maximum + 2.0e-10
        for rule in ("price", "sum", "sum_reverse", "sum_single", "greedy"):
            r = render(b, proof, c, (0, 10, 20, 90), rule)
            if rule != "sum_single":
                assert np.all(r[:-1] <= r[1:])
            assert (r @ c <= [0, 10, 20, 90]).all()


@pytest.mark.parametrize("seed", range(30))
def test_nonuniform_long_chain(seed):
    rng = np.random.default_rng(seed + 24)
    p = rng.random((184, 17)) ** 3
    q = p + (1 - p) * rng.random((184, 17))
    if seed % 2:
        q[:] = 1.0 - 1.0e-13
    w = rng.random(17)
    caps = rng.integers(1, 10, len(p))
    a = Topics(p, q, caps)
    b = Menu(p, q, w)
    ix = rng.permutation(len(p))
    shown = np.argsort(ix)[None, :] < np.arange(len(p) + 1)[:, None]
    np.testing.assert_allclose(b.prefix(ix), a.value(shown, w), atol=1.0e-10, rtol=1.0e-10)


def test_invalid_input():
    p = 0.4 * np.ones((3, 4))
    with pytest.raises(ValueError):
        Menu(p, p / 2, np.ones(4))
    b = Menu(p, p, np.ones(4))
    for ix in ([2, 2, 1], [0.0, 1.0, 2.0], [0, 1, -1], [0, 1, 2**42]):
        with pytest.raises(ValueError):
            b.prefix(ix)
