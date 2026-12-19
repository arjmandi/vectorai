from itertools import product
from math import comb

import numpy as np
import pytest

from src.displacement import Game


def sample(m, seed, n=5):
    r = np.random.default_rng(seed)
    j = r.integers(m, size=n)
    s = r.integers(-2, 4, size=(n, m))
    u = r.random((n, m))
    w = r.integers(-1, 3, size=n).astype(float)
    w[::2] = -np.inf
    return Game(s, u, j, w, r.random(n))


def brute(g, t):
    vectors = list(product([False, True], repeat=g.m))
    grades = {s: g.value(np.tile(s, (g.n, 1))) for s in vectors}
    value = np.zeros(g.n)
    effect = np.zeros_like(g.z)
    price = np.zeros_like(g.z)
    for s, gain in grades.items():
        k = sum(s)
        value += t**k * (1 - t) ** (g.m - k) * gain
        for j in range(g.m):
            if s[j]:
                continue
            change = grades[s[:j] + (True,) + s[j + 1 :]] - gain
            effect[:, j] += t**k * (1 - t) ** (g.m - 1 - k) * change
            price[:, j] += change / (g.m * comb(g.m - 1, k))
    return value, effect, price


@pytest.mark.parametrize("m,seed", list(product(range(1, 9), range(11))))
def test_exact_against_every_subset(m, seed):
    g = sample(m, seed)
    for t in (0.0, 0.173, 0.9, 1.0):
        v, e, p = brute(g, t)
        a, b = g.field(t)
        np.testing.assert_allclose(v, a, rtol=0, atol=1e-13)
        np.testing.assert_allclose(e, b, rtol=0, atol=1e-13)
    np.testing.assert_allclose(p, g.price(), atol=1e-13)
    np.testing.assert_array_equal(g.price(0), g.field(0)[1])


@pytest.mark.parametrize("m,seed", list(product(range(1, 14), range(9))))
def test_fundamental_theorem(m, seed):
    g = sample(m, seed)
    for t in (0.01, 0.25, 0.5, 1):
        p = g.price(t)
        assert np.max(abs(p)) <= 1 + 1e-13
        np.testing.assert_allclose(g.v + t * p.sum(1), g.field(t)[0], rtol=0, atol=1e-13)
        np.testing.assert_allclose(p, g.price(t, 12), rtol=0, atol=1e-13)


@pytest.mark.parametrize("seed", range(12))
def test_no_effect_of_reading_same_thing(seed):
    g = sample(10, seed)
    h = Game(g.z, g.u, g.j, g.z[g.i, g.j], g.u[g.i, g.j])
    np.testing.assert_array_equal(h.price()[g.i, g.j], 0.0)


def test_opening_replaced_even_if_it_would_outscore_everything():
    g = Game([[0, 1, 2]], [[0, 0.8, 0.4]], [0], [3], [1])
    assert g.value([[False, True, True]])[0] == 1
    assert g.value([[True, True, False]])[0] == 0.8
    assert g.value([[True, True, True]])[0] == 0.4
    np.testing.assert_allclose(g.price()[0].sum(), -0.6)
    assert g.price()[0, 0] < -0.5
    assert g.price()[0, 1] > 0


def test_a_less_confident_repeat_can_help_someone_else():
    g = Game([[3, 5]], [[0, 1]], [0], [5], [0])
    assert g.value([[False, True]])[0] == 0
    assert g.value([[True, False]])[0] == 0
    assert g.value([[True, True]])[0] == 1
    np.testing.assert_array_equal(g.price(), [[0.5, 0.5]])


@pytest.mark.parametrize("t", [-1, np.nan, np.inf, 1.1])
def test_bad_variable(t):
    g = sample(3, 149)
    with pytest.raises(ValueError):
        g.field(t)
    with pytest.raises(ValueError):
        g.price(t)


@pytest.mark.parametrize(
    "i,arg",
    [
        (0, [[np.inf]]),
        (0, [[np.nan]]),
        (0, []),
        (1, [[-0.1]]),
        (2, [1]),
        (2, [-1]),
        (2, [0.0]),
        (3, [np.inf]),
        (3, [np.nan]),
        (4, [1.01]),
        (4, [np.nan]),
    ],
)
def test_invalid_game(i, arg):
    config = [[[3]], [[1]], [0], [3], [1]]
    config[i] = arg
    with pytest.raises(ValueError):
        Game(*config)
