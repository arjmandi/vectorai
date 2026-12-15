import numpy as np
import pytest

from src.patience import field
from src.race import survival


@pytest.mark.parametrize("seed", range(60))
@pytest.mark.parametrize("tol", [0.1, 1e-4, 1e-9])
def test_field_against_random_sets(seed, tol):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(seed)
    m = 1 + seed % 5
    k = seed % 10
    a = torch.tensor(rng.normal(size=(3, m + k)) * (seed % 4) * 4 + 20, requires_grad=True)
    words = torch.tensor(rng.integers(1, 4300, size=a.shape))
    b = [1, 64, 512, 30000][(seed // 10) % 4]
    target = survival(a, words, m, [b], normalized=True)
    grad = torch.autograd.grad(target.log().sum(), a)[0]
    for mode in ["full", "stop", "shared"]:
        v = field(a.detach().numpy(), words.numpy(), m, b, tol, mode)
        np.testing.assert_allclose(v.probability, target[:, 0].detach(), rtol=tol + 2e-13)
        np.testing.assert_allclose(v.gradient, grad, atol=tol + 2e-13, rtol=0.0)
        assert np.all(v.full >= v.nodes)
        assert np.all(v.nodes >= v.shared)
        assert np.all(v.lower <= np.log(v.probability) + tol)
        assert np.all(v.gradient[:, :m] >= -tol)
        assert np.all(v.gradient[:, m:] <= tol)


@pytest.mark.parametrize("seed", range(24))
def test_larger_banks(seed):
    rng = np.random.default_rng(seed)
    m = 1 + seed % 4
    n = [500, 2048, 8192][seed // 4 % 3]
    z = rng.normal(size=(2, n)) * (1 + int(seed % 2) * 2)
    if seed % 3 == 0:
        z[:, :m] -= 13.0
    if seed % 3 == 1:
        z[:, m:] = 0.0
    c = rng.integers(1, 399, size=z.shape, dtype="i")
    gold = field(z, c, m, 300.0, 1e-12, "full")
    for mode in ["shared", "stop"]:
        for tol in (0.1, 1e-3, 1e-7):
            v = field(z, c, m, 300.0, tol, mode)
            np.testing.assert_allclose(v.probability, gold.probability, rtol=tol)
            np.testing.assert_allclose(v.gradient, gold.gradient, atol=tol, rtol=0)
        np.testing.assert_allclose(v.gradient.sum(1), 0.0, atol=2e-7)
        shifted = field(z - 37, c, m, 300.0, tol, mode)
        np.testing.assert_allclose(v.gradient, shifted.gradient, atol=2e-10)
    eps = 1e-5
    direction = rng.normal(size=z.shape)
    fd = (
        np.log(field(z + eps * direction, c, m, 300.0, 1e-12).probability)
        - np.log(field(z - eps * direction, c, m, 300.0, 1e-12).probability)
    ) / (2 * eps)
    np.testing.assert_allclose((direction * gold.gradient).sum(1), fd, atol=6e-8, rtol=1e-6)


@pytest.mark.parametrize("n,m", [(4096, 1), (10240, 3), (8, 8), (2, 2)])
def test_extreme(n, m):
    x = np.zeros((1, n))
    c = np.full_like(x, 2500, dtype="i")
    c[:, 1::2] = 80
    vals = field(x, c, m, 1e-4, tolerance=1e-10)
    import math

    np.testing.assert_allclose(vals.probability, 1 / math.comb(n, m), rtol=1e-10)
    np.testing.assert_allclose(vals.gradient.sum(1), 0.0, atol=1e-10)
    assert np.isfinite(vals.gradient).all()
    if n > 1000:
        assert vals.nodes[0] < vals.full[0] and vals.shared[0] > 0
    else:
        np.testing.assert_allclose(vals.gradient, 0.0, atol=1e-10)


def test_ranges():
    x = np.arange(8).reshape(1, -1)
    c = x + 1
    for z, b, m in [(x * 100, 1, 1), (x, -1, 2), (x, 1e100, 1), (x, 1, 0), (x, 5, 9)]:
        with pytest.raises(ValueError):
            field(z, c, m, b)
    for w in [x, x.astype("f"), c + 10**8]:
        with pytest.raises(ValueError):
            field(x, w, 1)
