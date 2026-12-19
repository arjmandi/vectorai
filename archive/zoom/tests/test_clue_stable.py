from itertools import product

import numpy as np
import pytest

from src.clue_reader import RATES, reference
from src.native import extension


@pytest.mark.parametrize("seed", range(200))
def test_exact(seed):
    m = extension("clue_stable")
    rng = np.random.default_rng(seed)
    n = 1 + int(rng.integers(8))
    x = rng.integers(-2, 6, size=(n, 2)) * 0.2
    if seed % 3 == 0:
        x = rng.random((n, 2))
    if seed % 5 == 1:
        x[:, 0] = np.maximum(x[:, 0], x[:, 1])
    if seed % 4 == 0:
        x = x[::-1]
    r = RATES if seed % 3 else np.array([0.0, 0.04, 1000.0])
    expected = reference(np.column_stack([np.ones(n), x]), r)[36::6]
    for f in (m.sweep, m.direct):
        y = f(x, r)
        assert np.all(y >= 0)
        np.testing.assert_allclose(y, expected, rtol=3e-13, atol=2e-15)
        assert np.array_equal(expected == 0, y == 0)


@pytest.mark.parametrize(
    "n,case",
    tuple(
        product(
            (1, 2, 63, 128, 513, 1535), ("ties", "rare", "crossed", "apart", "random", "narrow")
        )
    ),
)
def test_medium(n, case):
    m = extension("clue_stable")
    rng = np.random.default_rng(42)
    x = rng.random((n, 2))
    if case == "ties":
        x[:] = 0.3
    if case == "rare":
        x[:] = 0
        x[0, 0] = 1.0
        x[-1, 1] = 1.0
    if case == "crossed":
        x[:] = [1.0, 0.0]
        x[::2] = [0.0, 1.0]
    if case == "apart":
        x[:] = np.sort(x, axis=1)
    if case == "narrow":
        x[:] = [1.0, 1.0 - 1.0e-13]
        x[::2] = [1.0 - 1.0e-13, 1.0]
    rates = np.array([0.0, 1e-14, 0.03, 1.0, 2.0, 50.0])
    a = m.direct(x, rates)
    b = m.sweep(x, rates)
    assert np.all(b >= 0)
    np.testing.assert_allclose(a, b, rtol=2.0e-11, atol=1.0e-295)
    np.testing.assert_allclose(m.sweep(x[::-1], rates), b, rtol=2.0e-11, atol=1e-295)
    if case in ("ties", "apart"):
        assert not np.any(b)


def test_large_panel():
    m = extension("clue_stable")
    g = np.random.default_rng(234)
    x = g.normal(size=(131, 128)).astype("f")
    ids = np.array([[0, 1], [1, 1], [1, 0]])
    ptr = np.array([0, 31, 131])
    v = m.Positive(ptr, x)
    q = g.normal(size=(3, 3, 128)).astype("f")
    z = v.values(q, ids, RATES)
    for k, j in enumerate(ids.ravel()):
        y = x[ptr[j] : ptr[j + 1]].astype("d") @ q[k // 2, 1:].T
        np.testing.assert_allclose(z[:, k], m.sweep(y, RATES), rtol=1.0e-13, atol=1.0e-13)


def test_constraints():
    m = extension("clue_stable")
    with pytest.raises(ValueError):
        m.direct(np.ones((4, 2)), np.array([-2.0]))
    with pytest.raises(ValueError):
        m.sweep(np.ones((4, 1)), RATES)
    with pytest.raises(ValueError):
        m.Positive(np.array([0, 0]), np.ones((0, 128)))
