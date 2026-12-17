from itertools import product

import numpy as np
import pytest
import torch

from src.junction import Coupled, exchange
from src.junction_bound import (
    Iteration,
    candidate,
    certify,
    dominates,
    first_pass,
    logits,
    propagate,
    rounded,
)
from src.junction_net import Joint
from src.pointer import anchors


def parameters(seed, t, q):
    rng = torch.Generator().manual_seed(seed)

    def draw(n, *a):
        return torch.rand(3, n, 4, *a, dtype=torch.double, generator=rng)

    m, n = 0.1 + draw(t), 0.1 + draw(q)
    c = draw(t) * 25
    c[:, -1] = 0
    return m, c, draw(t, 12), n, draw(q, 12), draw(t, q) * 0.68


@pytest.mark.parametrize("t,q", [(1, 1), (3, 7), (15, 5), (100, 12)])
def test_residual_reaches_a_readout(t, q):
    torch.manual_seed(289)
    model = Joint("coupled").double().eval()
    args = parameters(3278, t, q)
    m, c, x, n, v, h = args
    ref, s = Coupled.apply(*args)
    old = torch.randn(3, t, 40, dtype=torch.double)
    valid = torch.ones(3, t, dtype=torch.bool)
    true = logits(model, old, x, ref, valid)
    count = Iteration.make(args)
    aux = count.barrier()
    assert (aux[0] > 0).all() and (aux[0] < 1).all()
    z = x
    for i in range(1, 9):
        z, r = count.advance(z)
        torch.testing.assert_close(z, exchange(*args, times=i)[0], atol=1e-11, rtol=0)
        a, b = count.radii(z, r, aux)
        assert torch.all(b <= a + 1e-12)
        assert dominates(ref, z, b) < 1e-12
        out = logits(model, old, x, z, valid)
        error = propagate(model, x, b, valid)
        assert dominates(true, out, error) < 1e-12
        j, good = certify(out.detach().numpy(), error.detach().numpy() + 1e-12)
        assert np.array_equal(candidate(true.detach().numpy())[good], j[good])
    rnd = torch.randn_like(z)
    a, b = count.radii(z + rnd, r - rnd.mean(1, keepdim=True), aux)
    assert dominates(ref, z + rnd, b) < 1e-11


@pytest.mark.parametrize("t", [1, 2, 3])
def test_sufficient_adversarial_corners(t):
    rng = np.random.default_rng(42)
    a = rng.integers(-2, 3, (49, t, 2)).astype(float)
    r = rng.random(a.shape)
    r[:10] *= 0
    j, proved = certify(a, r)
    assert proved.sum() >= 10
    for v in product([-1, 1], repeat=2 * t):
        trial = a + r * np.array(v).reshape(t, 2)
        assert np.array_equal(candidate(trial)[proved], j[proved])


@pytest.mark.parametrize("t", [1, 5, 30, 31, 60, 384])
def test_matches_actual_decoder(t):
    rng = np.random.default_rng(18)
    raw = rng.normal(size=(20, t, 3))
    raw[0] = 0
    b = anchors(rounded(raw))
    j, good = certify(raw[:, :, :2], np.zeros_like(raw[:, :, :2]))
    assert good.all()
    assert np.array_equal(j, (b[:, 0] * min(t, 30) + b[:, 1] - b[:, 0] - 1).astype(int))
    bad = np.zeros_like(raw[:, :, :2]) - 1
    with pytest.raises(ValueError):
        certify(raw[:, :, :2], bad)


def test_first():
    code = np.array([[1, 2, 3], [2, 2, 7]])
    cert = np.array([[0, 1, 0], [1, 1, 0]], dtype=bool)
    assert np.array_equal(first_pass(code, cert, (2, 6)), [6, 2, 0])
    cert[0, 0] = True
    with pytest.raises(ValueError):
        first_pass(code, cert, (2, 6))
    with pytest.raises(ValueError):
        rounded(np.array([np.inf]))
