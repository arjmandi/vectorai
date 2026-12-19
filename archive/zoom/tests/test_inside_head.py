import pytest

torch = pytest.importorskip("torch")
from src.inside_head import HEADS, Forecast, divergence, loss, partition  # noqa: E402


@pytest.mark.parametrize("seed", range(77))
def test_interval_entropy_and_reverse_mode(seed):
    g = torch.Generator().manual_seed(seed + 700)
    n = 2 + seed % 15
    a = torch.randn(6, n, 2, dtype=torch.double, generator=g)
    b = torch.randn(6, n, 2, dtype=torch.double, generator=g)
    if seed % 8 == 0:
        a[0, n - 1, 0] = 1e4
        a[0, 0, 1] = 1e4
    a.requires_grad_(True)
    mask = torch.rand(6, n, generator=g) > 0.26
    mask[:, 0] = True
    mask[:, -1] = True
    span = 1 + seed % 6
    pos = torch.arange(n)
    legal = (pos[None, :] >= pos[:, None]) & (pos[None, :] - pos[:, None] < span)
    allow = legal[None] & mask[:, :, None] & mask[:, None, :]
    ta = a[:, :, 0, None] + a[:, None, :, 1]
    tb = b[:, :, 0, None] + b[:, None, :, 1]

    def view(t):
        return t.masked_fill(~allow, -torch.inf).flatten(1)

    logz, mu = partition(a, mask, span)
    torch.testing.assert_close(logz, view(ta).logsumexp(1), atol=2e-10, rtol=0.0)
    observed = view(ta).softmax(1).reshape_as(ta)
    torch.testing.assert_close(
        mu, torch.stack([observed.sum(2), observed.sum(1)], 2), atol=3e-10, rtol=1e-12
    )
    d = torch.autograd.grad(logz.sum(), a)[0]
    torch.testing.assert_close(d, mu, atol=3e-10, rtol=0.0)
    k = 1.6
    target = view(tb / k).softmax(1)
    expected = (
        (
            view(ta / k).logsumexp(1)
            - view(tb / k).logsumexp(1)
            + (target * ((tb - ta) / k).flatten(1)).sum(1)
        )
        * k
        * k
    )
    got = divergence(a, b, mask, k, span)
    torch.testing.assert_close(got, expected, rtol=1e-11, atol=1e-10)
    torch.testing.assert_close(
        torch.autograd.grad(got.sum(), a)[0],
        torch.autograd.grad(expected.sum(), a)[0],
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.parametrize("name", HEADS)
def test_forecast_does_not_read_later_tokens(name):
    torch.manual_seed(71)
    w = Forecast(name, d=16)
    x = torch.randn(8, 21, 16)
    prior = torch.randn(8, 21, 2)
    y = w(x, prior)
    x[:, 7:] = 100
    prior[:, 7:] = -1e3
    r = w(x, prior)
    torch.testing.assert_close(r[:, :7], y[:, :7], atol=1e-6, rtol=1e-6)
    mask = torch.arange(20)[None, :].expand(8, -1) < 6
    target = torch.randn_like(y)
    a = loss(y, target, mask, name)
    b = loss(r, target, mask, name)
    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-6)
    b.backward()
    for p in w.parameters():
        if p.requires_grad:
            assert torch.isfinite(p.grad).all()


def test_mask():
    z = torch.zeros((2, 6, 2))
    with pytest.raises(ValueError):
        partition(z, torch.zeros((2, 6), dtype=torch.bool))
    with pytest.raises(ValueError):
        partition(z, torch.ones((2, 5), dtype=torch.bool))
    with pytest.raises(ValueError):
        partition(z, torch.ones((2, 6)))
