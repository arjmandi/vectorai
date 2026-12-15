from types import SimpleNamespace as Node

import pytest

torch = pytest.importorskip("torch")

from src.diagonal import Head  # noqa: E402
from src.diagonal_thin import Compact, compose, decode, into_columns, reduce, square  # noqa: E402


@pytest.mark.parametrize("seed", range(39))
def test_stripe(seed):
    torch.manual_seed(seed)
    n = 1 + seed
    w = min(n, (1, 2, n, 5, 23)[seed % 5])
    x = torch.randn((n, w), dtype=torch.double)
    if seed % 3 == 0:
        x = x.round()
    i, d = torch.arange(n)[:, None], torch.arange(w)
    x[i + d >= n] = -torch.inf
    dense = square(x)
    col = into_columns(x)
    for j in range(n):
        actual = col[j][col[j].isfinite()]
        expected = dense[:, j][dense[:, j].isfinite()]
        torch.testing.assert_close(actual, expected)
    vals = torch.randn((n, 64), dtype=torch.double)
    for trans in (False, True):
        pred = reduce(x, vals, trans)
        truth = (dense.T if trans else dense).softmax(1) @ vals
        torch.testing.assert_close(pred, truth, atol=1e-14, rtol=1e-14)
    for q in (-2.0, 0.0, 0.8):
        row = dense.softmax(1).argmax(1)
        col = dense.softmax(0).argmax(0)
        pairs = [[i, int(j)] for i, j in enumerate(row) if i == col[j] and dense[i, j] > q]
        assert decode(x, q, n) == pairs


def stub(size, h, width, dtype):
    nn = torch.nn

    def linear(m, n):
        return nn.Linear(m, n).to(dtype)

    def mlp(m, n):
        return Node(linear1=linear(m, m), linear2=linear(m, n), activate=nn.ReLU())

    class Boundary:
        def __init__(self):
            self.s_boundary_enum = mlp(width, width)
            self.e_boundary_enum = mlp(width, width)

        def __call__(self, x):
            def y(first):
                return first.linear2(first.activate(first.linear1(x)))

            return y(self.s_boundary_enum), y(self.e_boundary_enum)

    def triple():
        enum = Node(
            pos_embedding=nn.Embedding(size, h).to(dtype),
            s_mapping=linear(width, h),
            layer_norm=nn.LayerNorm(h, eps=1e-12).to(dtype),
        )
        interaction = Node(conv=nn.Conv2d(h, h, 5, padding=2).to(dtype))
        return enum, interaction, Node(mlp_scoring=mlp(h, 1))

    a, b, c = triple()
    d, e, f = triple()
    i, j, k = triple()
    agg = Node(
        span_enum_s=a,
        span_interaction_s=b,
        span_scoring_s=c,
        span_enum_e=d,
        span_interaction_e=e,
        span_scoring_e=f,
        W2_s=linear(width, width),
        W2_e=linear(width, width),
    )
    k.mlp_cls = linear(width, 1)
    return Node(
        boundary_representation=Node(boundary_aggregation=agg, boundary_enum=Boundary()),
        span_representation=Node(span_enum=i, span_interaction=j),
        span_scoring=k,
    )


@pytest.mark.parametrize("seed", range(37))
@torch.inference_mode()
def test_chain(seed):
    torch.manual_seed(437 + seed)
    n = seed + 1
    gap = (0, 4, n, 13, 77)[seed % 5]
    size = n + seed % 7
    width = 17 + 3 * (seed % 3)
    h = (1, 4, 8, 15, 64)[seed % 5]
    dtype = torch.float32 if seed % 3 else torch.double
    x = torch.randn(size=(n, width), dtype=dtype)
    cls = torch.randn(width, dtype=dtype)
    net = stub(size, h, width, dtype)
    gold = Head(net, gap, "gather")(cls, x, size)
    for method in (["factor"] if dtype == torch.float32 else []) + [
        "window",
        "tile",
        "gather",
        "shear",
    ]:
        opt = Compact(net, gap, method)
        reply = opt(cls, x, size)
        assert torch.equal(reply[-1], gold[-1])
        tol = 1e-5 if dtype == torch.float32 else 1e-12
        for z, w in zip(reply[:3], gold[:3], strict=True):
            torch.testing.assert_close(square(z), w, rtol=tol, atol=tol)
        matches = decode(*reply[2:], n)
        assert all(i <= j < min(i + gap + 1, n) for i, j in matches)


def test_errors():
    with pytest.raises(ValueError):
        compose()
    with pytest.raises(ValueError):
        into_columns(torch.zeros(2, 4))
    with pytest.raises(ValueError):
        decode(torch.zeros(2, 1), 0.0, 4)
    bad = torch.tensor([[1.0, 0.0], [1.0, 3.0]])
    with pytest.raises(ArithmeticError):
        decode(bad, 0.0, 2)
