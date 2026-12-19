import numpy as np
import pytest

from src.folio_law import discrepancy, field, fit_mass, fit_values


@pytest.mark.parametrize("seed", range(19))
def test_derivative_and_competition(seed):
    rng = np.random.default_rng(seed)
    q = 1 + seed
    k = 3 + seed * 3
    x = rng.normal(size=(q, k)) * (1 + 0.2 * seed)
    v = rng.normal(size=(k, 11))
    j = rng.choice(k, size=3 + seed, replace=False)
    w = np.exp(rng.normal(size=len(j)))
    vc = rng.normal(size=(len(j), 11))
    other = rng.normal(size=(q, 5))
    value = rng.normal(size=(5, 11))
    actual, pred, limit = discrepancy(x, v, j, w, vc, other, value)
    np.testing.assert_allclose(actual, pred, atol=1.0e-13)
    assert np.all(np.linalg.norm(actual, axis=1) <= limit[:, 0] + 1.0e-13)
    a = field(x)
    r, s, h, d = a.restrict(j, w)
    b = field(x[:, j], bias=np.log(w))
    np.testing.assert_allclose(np.log(r), b.log_mass - a.log_mass, atol=1.0e-13)
    np.testing.assert_allclose(s / r, b.slope - a.slope, atol=1.0e-13)
    np.testing.assert_allclose(h, b.prob, atol=1.0e-13)
    np.testing.assert_allclose(d, b.rate, atol=1.0e-13)
    f = 1.0e-5

    def measure(t):
        full = field(x, t)
        little = field(x[:, j], t, np.log(w))
        return np.column_stack(
            [full.log_mass, full.prob @ v, np.exp(little.log_mass - full.log_mass), little.prob]
        )

    np.testing.assert_allclose(
        (measure(1 + f) - measure(1 - f)) / (2 * f),
        np.column_stack([a.slope, a.rate @ v, s, d]),
        rtol=1e-7,
        atol=1e-8,
    )


def test_same_interior_different_total():
    for m in [2, 3, 200]:
        a = field(np.zeros((1, m)))
        assert np.isclose((a.prob @ np.ones(m))[0], 1.0)
        assert np.isclose(np.exp(a.log_mass.item()), m)
        assert np.isclose((field(np.zeros((1, m + 1))).prob @ np.r_[np.ones(m), 0])[0], m / (m + 1))


@pytest.mark.parametrize("delta", [-18.0, -3.0, -0.1, 0.0, 0.7, 2.0, 9.0])
def test_sharp_mass_bound(delta):
    a = field([[0.0, delta / 2]]).prob[0, 0]
    b = field([[delta, delta / 2]]).prob[0, 0]
    assert np.isclose(abs(b - a), np.tanh(abs(delta) / 4))


@pytest.mark.parametrize("step", [0, 0.2, 0.5])
def test_exact_recovery_duplicates(step):
    rng = np.random.default_rng(73465)
    v = rng.normal(size=(9, 6))
    x = rng.normal(size=(29, len(v)))
    mult = np.arange(1, 10)
    ids = np.repeat(np.arange(len(v)), mult)
    a = field(x[:, ids])
    j = mult.cumsum() - mult
    w = fit_mass(a.prob[:, j], a.rate[:, j], step, 0.01, 100.0)
    np.testing.assert_allclose(w, mult, atol=1.0e-10)
    _, _, h, d = a.restrict(j, w)
    u = fit_values(h, d, a.prob @ v[ids], a.rate @ v[ids], v, step, 0.01)
    np.testing.assert_allclose(u, v, atol=1.0e-10)


def test_invalid():
    x = np.ones((4, 2))
    for j, w in [([0], [0]), ([-1], [1]), ([0, 0], [1, 1]), ([], []), ([2], [1]), ([1], [np.inf])]:
        with pytest.raises(ValueError):
            field(x).restrict(j, np.array(w))
    for z in [[np.nan], [[np.nan]], [[]]]:
        with pytest.raises(ValueError):
            field(z)
