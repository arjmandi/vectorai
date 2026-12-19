import pytest
import torch

from src.junction import (
    Coupled,
    contraction,
    dense,
    error_bound,
    exchange,
    gradients,
    operator,
    validate,
)
from src.junction_net import Joint, match


def data(t=7, q=3, seed=118, links=2.0):
    rng = torch.Generator().manual_seed(seed)

    def draw(n, *tail):
        return torch.rand(2, n, 3, *tail, generator=rng, dtype=torch.double)

    m = draw(t) + 0.1
    n = draw(q) + 0.1
    c = draw(t) * 70
    c[:, -1] = 0
    return m, c, draw(t, 4) - 0.5, n, draw(q, 4) - 0.5, links * draw(t, q)


def close(x, y, gap=1e-12):
    torch.testing.assert_close(x, y, atol=gap, rtol=0)


@pytest.mark.parametrize("t,q", [(1, 1), (1, 5), (5, 1), (8, 8), (9, 3), (64, 18), (170, 34)])
def test_accuracy(t, q):
    args = data(t, q)
    m, c, u, n, v, h = args
    expect = dense(*args)
    result = Coupled.apply(*args)
    low = Coupled.apply(*(a.float() for a in args))
    for a, b, d in zip(result, expect, low, strict=True):
        close(a, b)
        close(a, d.double(), 5e-6)
    gz, gs = gradients(*args, *result)
    assert max(gz.abs().max(), gs.abs().max()) < 2e-12
    z, s = result
    assert (z <= 0.5).all() and (s >= -0.5).all()
    close(
        (m[..., None] * (z - u)).sum(1) + (n[..., None] * (s - v)).sum(1),
        torch.zeros_like(u[:, 0]),
        3e-12,
    )
    z0, s0 = Coupled.apply(m, c, 2 * torch.ones_like(u), n, 2 * torch.ones_like(v), h)
    close(z0, 2 * torch.ones_like(z))
    close(s0, 2 * torch.ones_like(s))


@pytest.mark.parametrize("t,q", [(1, 4), (5, 2), (18, 19)])
@pytest.mark.parametrize("loss", ["both", "document", "question"])
def test_adjoint(t, q, loss):
    args = [x.requires_grad_() for x in data(t, q)]

    def grad(fn):
        z, s = fn(*args)
        cost = 0
        if loss != "document":
            cost = cost + s.cos().sum()
        if loss != "question":
            cost = cost + (z**3).sum()
        return torch.autograd.grad(cost, args)

    for x, y in zip(grad(Coupled.apply), grad(dense), strict=True):
        close(x, y)


def test_finite_differences():
    args = [x[:1, :, :1].clone().requires_grad_() for x in data(3, 2)]

    def independent(m, c, u, n, v, h):
        return Coupled.apply(m, torch.nn.functional.pad(c[:, :-1], (0, 0, 0, 1)), u, n, v, h)

    assert torch.autograd.gradcheck(independent, args, fast_mode=True)


@pytest.mark.parametrize("times", [1, 2, 4, 8, 22])
def test_contraction(times):
    args = data(21, 7, links=0.1)
    m, c, u, n, v, h = args
    z, s = exchange(*args, times=times)
    ref, ask = dense(*args)
    rate = contraction(m, n, h)
    assert (rate < 1).all()

    def err(z):
        return (z - ref).abs().amax(dim=1)

    assert torch.all(err(z) <= rate[..., None] ** times * err(u) + 1e-13)
    b = error_bound(m, n, *gradients(*args, z, s))
    assert torch.all(err(z) <= b + 1e-13)
    assert torch.all((s - ask).abs().amax(dim=1) <= b + 1e-13)


def test_permutations_and_no_coupling():
    m, c, u, n, v, h = data()
    swap = torch.tensor([2, 0, 1])
    for fn in (Coupled.apply, exchange):
        z, s = fn(m, c, u, n, v, h)
        a, b = fn(m, c, u, n[:, swap], v[:, swap], h[..., swap])
        close(z, a)
        close(s[:, swap], b)
        a, b = fn(m, c, u, n, v, h * 0)
        close(a, dense(m, c, u, n, v, h * 0)[0])
        close(b, v)
    with pytest.raises(ValueError):
        validate(m, c, u, n, v, -h)
    with pytest.raises(ValueError):
        validate(m, c, u, n, v, h[:, :-1])
    with pytest.raises(ValueError):
        validate(m, c + 1, u, n, v, h)
    with pytest.raises(ValueError):
        exchange(m, c, u, n, v, h, times=0)


@pytest.mark.parametrize("q", [1, 3, 8, 17])
def test_cross_cut(q):
    half = q + 1
    m = torch.ones(1, 2 * half, 1, dtype=torch.double)
    n = torch.ones(1, q, 1, dtype=torch.double)
    h = torch.zeros(1, 2 * half, 1, q, dtype=torch.double)
    c = torch.zeros_like(m)
    c[:, half - 1] = 1

    def rank(h):
        mat = operator(m, c, n, h)
        return torch.linalg.matrix_rank(torch.linalg.inv(mat)[0, 0, :half, half : 2 * half]).item()

    assert rank(h) == 1
    for j in range(q):
        h[0, j, 0, j] = h[0, half + 1 + j, 0, j] = 1
    assert rank(h) == half


def test_geometric_alignment():
    rng = torch.Generator().manual_seed(74)
    scores = (torch.randn(5, 13, 7, generator=rng) * 100).requires_grad_()
    valid = torch.arange(13)[None] < torch.arange(8, 13)[:, None]
    mask = torch.arange(7)[None] < torch.arange(3, 8)[:, None]
    _, along, across, h = match(scores, mask, valid)
    assert (torch.linalg.svdvals(h) <= 1 + 1e-6).all()
    assert not h[~valid].any() and not h.transpose(1, 2)[~mask].any()
    assert torch.allclose(h * h, along * across, atol=2e-7)
    h.sum().backward()
    assert torch.isfinite(scores.grad).all()


@pytest.mark.parametrize("mode", ["coupled", "exchange"])
def test_padding_and_gradients(mode):
    torch.manual_seed(127)
    x = [
        torch.randn(2, 9, 384),
        torch.arange(9).expand(2, -1),
        torch.ones(2, 9, dtype=torch.bool),
        torch.randn(2, 384),
        torch.randn(2, 16, 160),
        torch.arange(16).expand(2, -1),
        torch.ones(2, 16, dtype=torch.bool),
        torch.randn(2, 9, 64),
        torch.rand(2, 9),
    ]
    x[2][0, 6:] = False
    x[6][0, 11:] = False
    model = Joint(mode).eval()
    pred = model(*x)
    one = [z[:1] if i == 3 else z[:1, : 11 if i in (4, 5, 6) else 6] for i, z in enumerate(x)]
    close(pred[0, :11], model(*one)[0], 3e-5)
    model.train()
    model(*x)[x[6]].mean().backward()
    for par in model.parameters():
        assert par.grad is not None and torch.isfinite(par.grad).all()
