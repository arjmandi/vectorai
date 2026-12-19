import numpy as np
import pytest

from src.discourse import Extension, affinities, normalize


@pytest.mark.parametrize("size", [1, 2, 7, 8, 16, 101])
@pytest.mark.parametrize("alpha", [0.0, 0.7, 0.95])
def test_gradient_equilibrium(size, alpha):
    rng = np.random.default_rng(1284 + size)
    x = normalize(rng.normal(size=(size, 15)))
    net = Extension(affinities(x @ x.T), alpha)
    u = rng.normal(size=(size, 3))
    exact = net.solve(u, "direct")
    assert net.error(u, exact) < 5e-13
    assert np.min(exact - u.min(axis=0)) >= -1.0e-12
    assert np.max(exact - u.max(axis=0)) <= 1.0e-12
    np.testing.assert_allclose(net.deg @ u, net.deg @ exact, atol=1e-10)
    assert np.allclose(net.solve(u, "step"), net.solve(u, steps=1))
    last = net.energy(u, u)
    for k in [1, 8, 20, 60]:
        z = net.solve(u, steps=k)
        assert np.max(np.abs(z - exact)) <= net.error(u, z) + 5e-13
        assert net.energy(u, z) <= last + 1.0e-10
        last = net.energy(u, z)
    np.testing.assert_allclose(net.solve(u, "direct")[:, :1], net.solve(u[:, :1], "direct"))
    for mode in ["step", "direct", "field", "shuffled"]:
        assert np.allclose(net.solve(np.ones((size, 1)), mode), 1)


def test_weighted_gradient():
    w = np.array([[0, 1, 1], [1, 1, 0], [1, 0, 4]])
    net = Extension(w)
    z = np.array([[1.0], [2.0], [3.0]])
    u = z[::-1]
    eps = 1e-5
    grad = -net.deg[:, None] * net.residual(u, z)
    for i in range(len(z)):
        d = np.zeros_like(z)
        d[i] = eps
        assert grad[i, 0] == pytest.approx(
            (net.energy(u, z + d) - net.energy(u, z - d)) / (2 * eps)
        )


@pytest.mark.parametrize(
    "w",
    [
        np.zeros((2, 2)),
        np.array([[1, 2], [3, 4]]),
        np.array([[-1]]),
        np.array([[np.inf]]),
        np.ones((2, 1)),
    ],
)
def test_invalid_graph(w):
    with pytest.raises(ValueError):
        Extension(w)
