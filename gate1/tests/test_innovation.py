import innovation as mod
import numpy as np
import pytest
from innovation_data import ORDER, items
from innovation_fit import assign, transitions
from machine.attributes import WIDTHS


@pytest.mark.parametrize("kind", mod.law.FAMILIES)
@pytest.mark.parametrize("k", (0, 1, 7, 21))
def test_round_trip(kind, k):
    n = 135
    rng = np.random.default_rng(591 + k)
    picks = np.zeros(n, dtype=int)
    picks[rng.choice(n, size=2 * k, replace=False)] = np.tile(np.arange(k) + 1, 2)
    cap = 1024
    idx = np.arange(mod.mode_count(cap, picks))
    b = mod.Basis(idx, picks)
    matrix = b.expand(np.eye(b.k + b.r))
    np.testing.assert_allclose(matrix.T @ matrix, np.eye(len(idx) + k), atol=2e-13)
    x = rng.standard_normal((n, 24))
    theta = b.fit(x, kind)
    data = mod.encode(b, theta, kind, cap, 1)
    dec, values, f = mod.read(data)
    assert f == kind and dec.k == k and np.array_equal(dec.labels, picks)
    np.testing.assert_allclose(b.project(x), b.project(b.project(x)), atol=1e-13)
    np.testing.assert_allclose(
        b.analyze(x), b.analyze(mod.law.endpoint(b.expand(theta), kind)), atol=2e-5
    )
    np.testing.assert_allclose(mod.solve(data)[0], mod.law.endpoint(dec.expand(values), f))
    for j in (0, -1, 50):
        bad = bytearray(data)
        bad[j] ^= 1
        with pytest.raises(ValueError):
            mod.read(bad)


def test_dependence():
    with pytest.raises(ValueError):
        mod.Basis(np.array([0]), np.tile([1] + [0] * 8, 8))
    with pytest.raises(ValueError):
        mod.Basis(np.array([0]), np.tile([2] + [0] * 8, 8))


def test_edit_data():
    assert tuple(f.order for f in items(10002, True)) == ORDER


def test_assignment():
    rng = np.random.default_rng(437)
    a = np.stack([rng.integers(0, n, 125) for n in WIDTHS], axis=1)
    b = a.copy()
    b[:40] = np.roll(a[:40], 1, axis=0)
    value = transitions(a, b)
    idx = np.flatnonzero(np.any(a != b, axis=1))
    groups = assign(value, idx, len(a), 4)
    assert np.array_equal(np.flatnonzero(groups), idx) and groups.max() == 4
