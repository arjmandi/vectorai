import numpy as np
import pytest


@pytest.mark.parametrize("seed", range(140))
def test_scan(seed):
    torch = pytest.importorskip("torch")
    from src.flow_model import Relax, reference

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    args = (1 + seed % 4, 1 + seed % 29, (1 + seed % 12) * 2)
    a = torch.randn(args, requires_grad=True)
    b = torch.rand(args)
    if seed % 10 == 0:
        b.round_()
    b.requires_grad_()
    rate = (0, 0, 1, 2, 4, 8, 17)[seed % 7]
    dy = torch.randn(args)
    z = Relax.apply(a, b, rate)
    r = reference(a, b, rate)
    torch.testing.assert_close(z, r, rtol=3e-6, atol=2e-6)
    x, y = torch.autograd.grad(z, (a, b), dy)
    u, v = torch.autograd.grad(r, (a, b), dy)
    torch.testing.assert_close(x, u, rtol=3e-6, atol=2e-6)
    torch.testing.assert_close(y, v, rtol=3e-6, atol=2e-6)


@pytest.mark.parametrize("seed", range(20))
def test_semigroup(seed):
    torch = pytest.importorskip("torch")
    from src.flow_model import Relax, retain

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g = torch.randn(2, 31, 16)
    a = torch.randn_like(g)
    steps = 2 + seed % 7
    coarse = retain(g, 0)
    torch.testing.assert_close(coarse, retain(g, -1), rtol=1e-6, atol=1e-7)
    z = Relax.apply(a, coarse, 0)
    finer = coarse.pow(1 / steps).repeat_interleave(steps, dim=1)
    f = Relax.apply(a.repeat_interleave(steps, dim=1), finer, 0)
    torch.testing.assert_close(z[:, :, :8], f[:, steps - 1 :: steps, :8], atol=2e-6, rtol=3e-6)
    torch.testing.assert_close(z[:, :, 8:], f[:, ::steps, 8:], atol=2e-6, rtol=3e-6)
    assert (retain(g, 1) >= retain(g, steps) - 2e-7).all()
    assert (retain(g, steps) >= coarse - 2e-7).all()


@pytest.mark.parametrize("name", ["local", "flow"])
def test_padding(name):
    torch = pytest.importorskip("torch")
    from src.flow_model import Flow

    torch.manual_seed(1957)
    torch.set_num_threads(1)
    m = Flow(24, 5, name).eval()
    a = torch.randint(100, 3000, (3, 16))
    b = torch.randint(1, 11, (3, 16))
    b[0, 8:] = 0
    z = m(a, b)
    torch.testing.assert_close(z, m(a, b, slow=True))
    torch.testing.assert_close(z[0, :8], m(a[:1, :8], b[:1, :8])[0])
    torch.testing.assert_close(z, m(a, b, steps=-1))
    m.compile_table()
    torch.testing.assert_close(m(a, b), z, atol=2e-6, rtol=1e-5)
    assert m.train().cache is None
    with pytest.raises(RuntimeError):
        m.compile_table()


def test_shape():
    pytest.importorskip("torch")
    from src.native import extension

    x = np.array([[[1.0, 2.0]]], "f")
    with pytest.raises(ValueError):
        extension("flow_scan").solve(x, x, -1)
    with pytest.raises(ValueError):
        extension("flow_scan").solve(x, x[:, :, :1], 0)
    with pytest.raises(ValueError):
        extension("flow_scan").adjoint(x, x, x[:, :, :1], x, 0)
