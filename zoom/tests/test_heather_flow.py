import numpy as np
import pytest

from src.heather_flow import bound, bridge, check_law, peak, prepare, statistics, words


def test_cancellation_hidden_by_subtraction():
    a = np.array([0.1, 0.1, 0.8])
    b = a[::-1]
    vals = statistics(a, b)
    assert a[1] - b[1] == 0 and vals[1, 6] > 0.05
    assert vals[0, 6] == vals[2, 6] == 0
    assert np.allclose(vals[:, 7].sum(), 1)
    p = prepare(a)
    c, t = peak(p, p[::-1], [0, 1, 2])
    assert np.allclose(t, [0, 0.5, 1])
    assert np.allclose(c, np.maximum(p, p[::-1]) + vals[:, 6])


def test_support_flat_law_extreme_odds_and_rounding():
    rng = np.random.default_rng(8826)
    cases = [
        (np.ones(7) / 7, np.ones(7) / 7),
        (np.array([1.0, 0, 0]), np.array([0, 1.0, 0])),
        (np.array([0, 0.5, 0.5]), np.array([0, 0.5, 0.5])),
    ]
    for n in (2, 4, 19, 65, 123):
        for concentration in (0.03, 0.4, 1, 5):
            a, b = rng.dirichlet(np.full(n, concentration), 2)
            cases.append((a, b))
    for a, b in cases:
        row = check_law(a, b, 12)
        assert row["miss16"] <= row["miss4"] + 1e-12
        z, w = prepare(a), prepare(b)
        grid = bridge(z, w, np.arange(901) / 900)
        for k in (1, 3, 7, 16):
            band = bound(z, w, k)
            assert np.all(grid.max(0) <= band.hi + 1e-12)
            assert np.all(band.hi >= band.lo - 1e-12)
        p = statistics(a, b)
        assert np.allclose(p[:, :2].sum(0), [1, 1])


def test_word_address_and_outside_mass_conserved():
    x = np.array([0, 0, -1, 1, 2, 2, -1])
    p = np.eye(8)
    z = words(x, p)
    assert z.shape == (4, 8) and z[3].tolist() == [0, 0, 1, 0, 0, 0, 1, 1]
    with pytest.raises(ValueError):
        prepare(np.array([0.8, 0.5]))
