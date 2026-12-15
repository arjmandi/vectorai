from itertools import product

import numpy as np
import pytest

from src.clue_reader import RATES, ROLES, bank, reference, selected, signal
from src.clue_text import Sections, cells, split
from src.native import extension
from src.static_tables import normalize


@pytest.mark.parametrize("seed", range(140))
def test_exact(seed):
    rng = np.random.default_rng(seed)
    n = 1 + int(rng.integers(8))
    x = rng.integers(-2, 5, size=(n, 3)) * 0.22
    if seed % 4 == 0:
        x[:] = x[0]
    elif seed % 4 == 1:
        x[:, 1:] = rng.normal(size=(n, 2))
    rates = np.array([0.0, 0.01, 100.0]) if seed % 2 else RATES
    y = extension("clue_peaks").simple(x, rates)
    np.testing.assert_allclose(y, reference(x, rates), atol=2e-7, rtol=2e-7)
    for k in (31, 37, 43):
        assert y[k + 3] >= y[k + 4] - 1e-6 and y[k + 5] >= -1e-6
        assert y[k + 3] <= min(y[k + 1], y[k + 2]) + 1e-6


@pytest.mark.parametrize("seed", range(19))
def test_multi(seed):
    rng = np.random.default_rng(seed)
    ptr = np.array([0, 2, 6, 9, 10], "i")
    x = normalize(rng.normal(size=(10, 128)).astype("f"))
    q = normalize(rng.normal(size=(9, 128)).astype("f")).reshape(3, 3, 128)
    ids = np.array([[0, 1], [2, 3], [1, 2]])
    reader = bank(Sections(ptr, x))
    expected = []
    for i, arr in enumerate(ids):
        for j in arr:
            expected.append(reference(x[ptr[j] : ptr[j + 1]].astype("d") @ q[i].T))
    expected = np.array(expected).T
    for role in ROLES[2:]:
        a = signal(reader, q, ids, role)
        row = selected(role)
        np.testing.assert_allclose(a[row], expected[row], atol=3e-7, rtol=3e-7)


@pytest.mark.parametrize("n,eps", tuple(product(range(1, 7), (1e-4, 0.02, 0.1))))
def test_rounding(n, eps):
    g = np.random.default_rng(n)
    x = g.normal(size=(n, 3))
    y = x + g.uniform(-eps, eps, size=x.shape)
    f = extension("clue_peaks").simple
    diff = np.abs(f(x, RATES) - f(y, RATES))
    for k in (7, 13, 19, 25, 31, 37, 43):
        assert diff[k : k + 5].max() <= eps + 1e-6
        assert diff[k + 5] <= 2 * eps + 1e-6


def test_separated_alternation():
    x = np.array([[0, 1, 0], [0, 0, 1]] * 4)
    got = extension("clue_peaks").simple(x, np.array([0.0, 1.0, 1e8]))
    assert got[34] == 1 and got[35] == 0 and got[46] == 0
    assert 0 < got[40] < 1
    assert list(split([[], [3], [3, 4], [1, 2, 3]])) == [[], [], [3], [3], [3], [4], [1], [2, 3]]
    assert list(map(len, cells(list(range(33))))) == [16, 16, 1]


def test_empty():
    f = extension("clue_peaks").simple
    with pytest.raises(ValueError):
        f(np.zeros((0, 3)), RATES)
    with pytest.raises(ValueError):
        f(np.zeros((1, 3)), -RATES)
    with pytest.raises(ValueError):
        f(np.ones((3, 4)), RATES)
    with pytest.raises(ValueError):
        bank(Sections(np.array([0, 0, 1], "i"), np.ones((1, 128), "f")))
