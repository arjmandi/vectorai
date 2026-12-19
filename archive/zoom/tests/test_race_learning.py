"""Independent differentiation of the actual training objective and its inputs."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from src.race_learning import Correction, append, objective  # noqa: E402


@pytest.mark.parametrize(
    "kind", ["local", "solo", "ordered", "combined", "same", "mean", "integral", "joint"]
)
@pytest.mark.parametrize("required", [1, 2, 3, 4])
@pytest.mark.parametrize("budget", [128.0, 1024.0])
def test_gradient(kind, required, budget):
    rng = np.random.default_rng(required + int(budget))
    x = torch.from_numpy(rng.normal(size=(2, 13))).requires_grad_()
    w = rng.integers(10, 600, x.shape, dtype="i")
    order = torch.from_numpy(np.stack([rng.permutation(x.shape[1]) for _ in range(2)]))

    def f(z):
        return objective(z, w, order, required, budget, kind, 1.0e-11).sum()

    f(x).backward()
    assert x.grad.abs().max().item() > 0
    assert x.grad.sum(1).abs().max().item() < 1.0e-9
    for _ in range(3):
        v = torch.from_numpy(rng.normal(size=x.shape))
        h = 2.0e-5
        a = (f(x + h * v) - f(x - h * v)).item() / (2 * h)
        assert np.isclose(a, (x.grad * v).sum().item(), rtol=2.0e-6, atol=2.0e-7)


@pytest.mark.parametrize("seed", range(19))
@pytest.mark.parametrize("context", [True, False])
def test_equivariance(seed, context):
    r = np.random.default_rng(seed)
    torch.manual_seed(seed)
    a = r.normal(size=(3, 64))
    w = r.integers(5, 513, a.shape)
    x = append(a, w)
    ix = r.permutation(a.shape[1])
    y = append(a[:, ix], w[:, ix])
    assert np.allclose(x[:, ix], y, atol=1.0e-6)
    model = Correction(x.shape[-1], context).double().eval()

    def f(v, p):
        return model(torch.tensor(v).double(), torch.tensor(p).double()).detach().numpy()

    z = f(x, a)
    assert np.all(np.abs(z) <= 2.5)
    assert np.allclose(z[:, ix], f(y, a[:, ix]), atol=1.0e-6)
