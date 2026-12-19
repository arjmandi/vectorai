import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.subview_net import (  # noqa: E402
    READOUT,
    Reader,
    distribution,
    objective,
)


@pytest.fixture(scope="module", autouse=True)
def thread_limit():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("seed", range(64))
def test_directional_capacity(seed):
    k = 1 + seed % 28
    g = torch.Generator().manual_seed(seed)

    def x(*a):
        return torch.randn(*a, generator=g)

    size = torch.randint(0, 6, (5, k), generator=g)
    size[0, :] = 0
    z = x(5, k)
    t = x(5, k, 2)
    a = distribution(z, x(5, k, k), x(5, k, k), t, size.float())
    h = a["h"]
    d = a["d"]
    assert torch.all(d >= 0) and torch.all(torch.tril(d) == 0)
    assert torch.all(d.sum(-1) <= h + 1e-6)
    assert torch.all(d.sum(-2) <= h + 1e-6)
    assert torch.all(h[size == 0] == 0)
    value = h.sum(-1) - d.sum((1, 2))
    torch.testing.assert_close(a["balanced"], value, atol=5e-7, rtol=1e-5)
    expected = (a["directional"] + 0.5 * a["disagreement"]).clamp_max(1)
    torch.testing.assert_close(value, expected, rtol=1e-5, atol=5e-7)


def inputs(k, live):
    size = torch.randint(0, 10, (5, k))
    size[:, live:] = 0
    return dict(
        size=size,
        atom=torch.randn(5, k, 5),
        whole=torch.randn(5, 6),
        count=torch.full((5,), live),
        pairs=torch.randint(0, 3, (5, k, k)),
        grade=torch.rand(5),
        target=torch.randint(1, 8, (5,)),
        h=(size >= 1).int(),
        d=torch.zeros(5, k, k),
        group=torch.tensor([0, 0, 1, 1, 1]),
        widths=torch.tensor([2, 3]),
    )


@pytest.mark.parametrize("seed", range(20))
def test_levels_and_derivatives(seed):
    torch.manual_seed(100 + seed)
    x = inputs(1 + seed % 15, seed % 14)
    net = Reader(5, 6)
    for extra in [False, True]:
        net.zero_grad(set_to_none=True)
        a = net(x)
        loss, value = objective(a, x, extra)
        assert np.isfinite(loss.item()) and np.isfinite(value.item())
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        assert all(torch.all((a[key] >= 0) & (a[key] <= 1)) for key in READOUT)
    net.eval()
    a = net(x)
    for name in ("target", "grade", "h", "d"):
        x[name][:] = 0
    b = net(x)
    assert all(torch.equal(a[key], b[key]) for key in a)


def test_resize_without_seeing_the_rest_of_the_batch():
    torch.manual_seed(419)
    net = Reader(5, 6).eval()
    x = inputs(28, 6)
    a = net(x)
    x["atom"] = x["atom"][:1, :6]
    x["pairs"] = x["pairs"][:1, :6, :6]
    x["size"] = x["size"][:1, :6]
    x["count"] = x["count"][:1]
    x["whole"] = x["whole"][:1]
    b = net(x)
    for key in READOUT:
        torch.testing.assert_close(a[key][:1], b[key], atol=2e-6, rtol=1e-6)
    torch.testing.assert_close(a["d"][:1, :6, :6], b["d"], atol=2e-6, rtol=1e-6)
