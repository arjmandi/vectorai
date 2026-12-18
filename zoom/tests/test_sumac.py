import numpy as np
import pytest

from src.sumac import combine, dense, energies, evolution, gains, partitions, rates


def test_partial_terminal_cells_and_projection_identities():
    rng = np.random.default_rng(42)
    for n in (1, 3, 7, 16, 63, 69, 137):
        m = np.exp(rng.normal(size=n))
        p = partitions(m)
        for i, a in enumerate(p):
            np.testing.assert_allclose(m[:, None] * a, a.T * m, atol=1e-14)
            for j, b in enumerate(p):
                np.testing.assert_allclose(a @ b, p[max(i, j)], atol=1e-14)


def test_one_update_and_flow():
    rng = np.random.default_rng(108)
    for n in (1, 3, 11, 15, 16, 24, 63, 64, 65, 123):
        u = rng.normal(size=(n, 4))
        m = np.exp(2 * rng.normal(size=n))
        strength = np.exp(rng.normal(size=4))
        p = partitions(m)
        direct = u - np.tensordot(strength, u - p[1:] @ u, axes=1) / (1 + strength.sum())
        np.testing.assert_allclose(direct, evolution(u, m, strength, "step"), atol=1e-12)
        val = energies(u, m, strength, u)
        for t in (0, 0.12, 1, 6, None):
            z = evolution(u, m, strength, time=t)
            np.testing.assert_allclose(z, dense(u, m, strength, t), atol=1e-10)
            np.testing.assert_allclose(m @ z, m @ u, atol=1e-10)
            np.testing.assert_allclose(z, evolution(u, 21 * m, strength, time=t), atol=1e-12)
            nextval = energies(u, m, strength, z)
            assert nextval <= val + 1e-11
            val = nextval
        assert val <= energies(u, m, strength, direct) + 1e-11


def test_resolution_and_mass_energy():
    rng = np.random.default_rng(149)
    n = 67
    m = np.exp(rng.normal(size=n))
    u = rng.normal(size=(n, 3))
    strength = np.arange(4)[::-1]
    h = gains(strength)
    assert np.all(h <= gains(strength, "step") + 1e-14)
    np.testing.assert_allclose(gains(strength, time=0), 1)
    p = partitions(m) @ u
    z = combine(p, h)
    detail_energy = np.einsum("aji,aji,j->a", np.diff(p, axis=0), np.diff(p, axis=0), m)
    for k in range(5):
        h0 = h.copy()
        h0[:k] = 0
        residual = combine(p, h0) - z
        np.testing.assert_allclose(
            np.sum(m[:, None] * residual**2), (h[:k] ** 2) @ detail_energy[:k], atol=1e-11
        )
    np.testing.assert_allclose(evolution(u, m, np.zeros(4)), u, atol=1e-12)


def test_reject_invalid_operators():
    for mass in ([0], [], [-2], [np.inf]):
        with pytest.raises(ValueError):
            partitions(mass)
    with pytest.raises(ValueError):
        partitions([1, 1], (2, 3))
    with pytest.raises(ValueError):
        rates([0, -1])
    with pytest.raises(ValueError):
        gains([1], time=-1)
