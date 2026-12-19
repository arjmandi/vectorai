import numpy as np
import pytest

from src.feather import dense, pyramid, reconstruct, residual, solve


def sample(n, seed=None):
    rng = np.random.default_rng(n if seed is None else seed)
    m = np.exp(rng.uniform(-2, 3, (2, n, 3)))
    c = np.exp(rng.uniform(-1, 4, m.shape))
    c[:, -1] = 0
    signal = rng.normal(size=(*m.shape, 5))
    return m, c, signal


@pytest.mark.parametrize("n", list(range(1, 26)) + [31, 32, 63, 128, 191])
def test_alternate_endpoints(n):
    m, c, x = sample(n)
    z = solve(m, c, x)
    np.testing.assert_allclose(z, dense(m, c, x), atol=2e-13)
    assert np.abs(residual(m, c, x, z)).max() < 1e-12
    np.testing.assert_allclose((m[..., None] * z).sum(1), (m[..., None] * x).sum(1), atol=1e-11)
    assert (z <= x.max(1, keepdims=True) + 1e-12).all() and (
        z >= x.min(1, keepdims=True) - 1e-12
    ).all()
    for k in (n, 12, 5, 2, 1):
        coarse, layers = pyramid(m, c, x, k)
        np.testing.assert_allclose(solve(*coarse), z[:, :: 2 ** len(layers)], atol=1e-12)
        np.testing.assert_allclose(reconstruct(coarse, layers), z, atol=1e-12)
        assert sum(t.nbytes for t in layers) + sum(t.nbytes for t in coarse) == sum(
            t.nbytes for t in (m, c, x)
        )
    a = solve(*(t.astype("f") for t in (m, c, x)))
    np.testing.assert_allclose(a, z, rtol=0, atol=1e-6)
    np.testing.assert_allclose(solve(13 * m, 13 * c, x), z, atol=2e-12)
    np.testing.assert_allclose(solve(m, c, x * m[..., None], False), z, atol=2e-12)


@pytest.mark.parametrize("k", range(1, 10))
def test_no_effect_across_cuts(k):
    m, c, x = sample(11, k)
    c[:, k - 1] = 0
    z = solve(m, c, x)
    np.testing.assert_allclose(z[:, :k], solve(m[:, :k], c[:, :k], x[:, :k]), atol=1e-13)
    x[:, k:] = 1e6
    np.testing.assert_array_equal(z[:, :k], solve(m, c, x)[:, :k])
    np.testing.assert_allclose(x, solve(m, c * 0, x), atol=1e-10)
    for a, b in [(m * 0, c), (-m, c), (m, -c), (m, c + 1), (m, c[:, :-1])]:
        with pytest.raises(ValueError):
            solve(a, b, x)


@pytest.mark.parametrize("n", [1, 2, 3, 7, 24, 55])
def test_derivative(n):
    torch = pytest.importorskip("torch")
    from src.feather_torch import Equilibrium, update

    m, c, x = [torch.tensor(t, requires_grad=True) for t in sample(n)]
    z = Equilibrium.apply(m, c, x)
    with torch.no_grad():
        fast = update(m, c, x)
        if n > 1:
            edge = c[:, :-1]
            prev = torch.nn.functional.pad(edge, (0, 0, 1, 0))
            estimate = x - torch.tensor(residual(m.numpy(), c.numpy(), x.numpy(), x.numpy())) / (
                m + prev + c
            ).unsqueeze(-1)
            torch.testing.assert_close(fast, estimate)
    d = torch.diff(torch.eye(n, dtype=torch.float64), dim=0)
    a = torch.diag_embed(m.transpose(1, 2)) + d.T @ (c[:, :-1].transpose(1, 2).unsqueeze(-1) * d)
    truth = torch.linalg.solve(a, (m[..., None] * x).transpose(1, 2)).transpose(1, 2)
    torch.testing.assert_close(z, truth)
    target = torch.cos(x.detach() * 1.7)
    for f, g in zip(*(torch.autograd.grad(u, (m, c, x), target) for u in (z, truth)), strict=True):
        torch.testing.assert_close(f, g, atol=1e-12, rtol=1e-10)
