import numpy as np
import pytest
import torch

from src.voice_encoder import normalize
from src.voice_fit import (
    ANGLE,
    KL,
    SCALE,
    Attention,
    geometry,
    objective,
    owner,
    pool,
    probabilities,
)


def test_unit_features():
    rng = np.random.default_rng(108)
    v = normalize(rng.normal(size=(11, 6)))
    p = np.array([0, 5, 6, 9, 11])
    c = rng.integers(1, 10, len(v))
    out = geometry(v, p, c)
    assert out.shape == (11, 16)
    for a, b in zip(p, p[1:], strict=False):
        for i in range(a, b):
            support = np.sum(v[a:b] * c[a:b, None], axis=0) - c[i] * v[i]
            w = 0 if b - a == 1 else v[i] @ support / np.linalg.norm(support)
            assert out[i, 4] == pytest.approx(w, abs=1e-14)
        assert out[a, 11] == 0 and out[b - 1, 12] == 0
    with pytest.raises(ValueError):
        geometry(v, p, np.zeros(len(v)))


@pytest.mark.parametrize("seed", range(6))
def test_derivative(seed):
    rng = np.random.default_rng(seed)
    n = 4
    src = owner(np.array([0, 1, 6, 8, 17]))
    dst = owner(np.array([0, 4, 5, 9, 11]))
    c = torch.tensor(rng.integers(1, 20, len(src)), dtype=torch.double)
    u = torch.tensor(normalize(rng.normal(size=(len(src), 22))))
    z = torch.tensor(normalize(rng.normal(size=(len(dst), 22))))
    logit = torch.tensor(rng.uniform(-3, 3, len(src)), requires_grad=True)
    total, metrics = objective(u, c, src, z, dst, n, logit)
    total.backward()
    with torch.no_grad():
        pi, w = probabilities(c, src, n, logit)
        q = pool(u, w, src, n)
        alpha = 1 / torch.bincount(dst)[dst].double() / n
        h = torch.nn.functional.one_hot(dst, n).double()
        a = torch.softmax(SCALE * z @ q.T, dim=1)
        g = ((SCALE * (a - h) - ANGLE * h) * alpha[:, None]).T @ z
        expected = torch.zeros_like(logit)
        for j in range(n):
            sel = src == j
            assert float(pi[sel].sum()) == pytest.approx(1)
            assert float(w[sel].sum()) == pytest.approx(1)
            v = w[sel] @ u[sel]
            tangent = g[j] - (q[j] @ g[j]) * q[j]
            expected[sel] = w[sel] * (
                u[sel] @ tangent / v.norm() + KL / n * (logit[sel] - w[sel] @ logit[sel])
            )
        torch.testing.assert_close(logit.grad, expected, rtol=1e-10, atol=1e-12)
        assert metrics[3] >= 0 and 0 <= metrics[4] <= 1 + 1e-12


def test_start():
    model = Attention()
    x = torch.randn(60, 219)
    assert torch.equal(model(x), torch.zeros(60))
    model.net[-1].weight.data.fill_(100)
    assert (model(x).abs() <= 3).all()
