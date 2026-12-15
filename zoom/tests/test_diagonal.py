from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.diagonal import Conv, Strip, score_bound  # noqa: E402
from src.native import extension  # noqa: E402

METHODS = ("tile", "shear", "gather", "factor")


def random_layer(h, width, n, seed, dtype=torch.float32):
    m = torch.nn
    torch.manual_seed(seed)
    norm = m.LayerNorm(h, eps=1e-12)
    with torch.no_grad():
        norm.weight.normal_()
        norm.bias.normal_()
    e = SimpleNamespace(
        pos_embedding=m.Embedding(n, h).to(dtype),
        layer_norm=norm.to(dtype),
        s_mapping=m.Linear(width, h).to(dtype),
    )
    conv = m.Conv2d(h, h, 5, padding=2).to(dtype)
    score = SimpleNamespace(
        linear1=m.Linear(h, h).to(dtype),
        linear2=m.Linear(h, 1).to(dtype),
    )
    return e, conv, score


def standard(layer, s, e, band, last):
    enum, conv, score = layer
    i = torch.arange(len(s))
    delta = i[None, :] - i[:, None]
    valid = (delta >= 0) & (delta <= band.gap) & (i < band.n) & (i[:, None] < band.n)
    merged = enum.s_mapping(s)[:, None] + enum.s_mapping(e)[None, :]
    feat = enum.layer_norm(merged + enum.pos_embedding(delta.abs()))
    if last:
        feat = feat * valid.unsqueeze(-1)
    convolved = conv(feat.permute(2, 0, 1)[None])[0].permute(1, 2, 0)
    logits = score.linear2(score.linear1(convolved).relu()).squeeze(-1)
    assert float(logits.abs().max()) <= score_bound(*layer) + 1e-7
    return logits.masked_fill(~valid, -torch.inf)[: band.n, : band.n]


@pytest.mark.parametrize("seed", range(44))
@torch.inference_mode()
def test_all(seed):
    rng = np.random.default_rng(seed)
    n = 1 if seed == 0 else int(rng.integers(1, 41))
    gap = (0, 1, n - 1, 11, 77, 3, n // 2)[seed % 7]
    band = Strip(n, n + int(rng.choice([0, 1, 2, 6, 9])), gap)
    h = (1, 4, 7, 16, 64)[seed % 5]
    layer = random_layer(h, 19, max(band.size, 3), seed)
    s = torch.randn((band.size, 19))
    e = torch.randn_like(s)
    for last in (False, True):
        expected = standard(layer, s, e, band, last)
        for method in METHODS:
            fast = Conv(layer, gap, method)(band, s, e, last)
            torch.testing.assert_close(fast, expected, rtol=2e-5, atol=1e-5)
    assert len(band.addresses[0]) == sum(min(n - i, gap + 1) for i in range(n))


@pytest.mark.parametrize("n", [1, 7, 18, 30])
@pytest.mark.parametrize("gap", [0, 4, 12, 31])
@torch.inference_mode()
def test_double(n, gap):
    for method in METHODS[:-1]:
        band = Strip(n, n + 4, gap)
        layer = random_layer(6, 4, n + 4, n + gap, torch.float64)
        s, e = torch.randn((2, band.size, 4), dtype=torch.float64)
        for last in (True, False):
            a = standard(layer, s, e, band, last)
            b = Conv(layer, gap, method)(band, s, e, last)
            torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)


def test_native_errors():
    bad = np.zeros((1, 2), "f")
    with pytest.raises(ValueError):
        extension("diagonal").field(*([bad] * 6))
    with pytest.raises(ValueError):
        Strip(0, 4, 3)
    with pytest.raises(ValueError):
        Strip(5, 4, 3)
    with pytest.raises(ValueError):
        Strip(2, 4, -1)


def test_decode():
    pytest.importorskip("safetensors")
    from experiments.diagonal_reader import TensorRequest, decode, materialize
    from src.enumeration import Request

    matrix = torch.full((4, 4), -torch.inf)
    matrix.triu_()
    matrix.fill_diagonal_(1.0)
    matrix[0, 2] = 2
    matrix[1, 1] = 2
    assert decode(matrix, 1, 4) == [[0, 2], [1, 1]]
    assert decode(matrix, 2, 4) == []
    with pytest.raises(ArithmeticError):
        decode(matrix, -1, 2)
    item = TensorRequest(None, None, None, 2, 4, ((0, 2), (2, 4)), False)
    req = Request(("Q",), ("Hi", "a"))
    assert materialize(req, item, [[0, 0], [1, 1]]) == [(0, 2, "Hi"), (3, 4, "a")]
    with pytest.raises(ValueError):
        item.spans([[0, 2]])
    with pytest.raises(ValueError):
        item.spans([[1, 0]])


@pytest.mark.parametrize("seed", range(8))
def test_integer_replay(seed):
    from src.diagonal_bound import upper

    layer = random_layer(2 + seed, 7, 17, seed)
    previous = float("inf")
    for precision in (1, 3, 6, 12, 20, 24, 32):
        num, den = upper(layer, precision)
        assert isinstance(num, int) and den == 1 << (4 * precision)
        assert num / den <= previous
        previous = num / den
    # Compare to the uncomposed Cauchy bound. The floating helper separately
    # composes two linear maps and centers their rows, giving a tighter bound.
    e, conv, score = layer
    norm = e.layer_norm
    h = len(norm.weight)
    w = conv.weight.double().abs().flatten(2).transpose(1, 2)
    size = ((w * norm.weight.double()).square().sum(2) * h).sqrt()
    bound = (size + w @ norm.bias.double().abs()).sum(1) + conv.bias.double().abs()
    for linear in (score.linear1, score.linear2):
        bound = linear.weight.double().abs() @ bound + linear.bias.double().abs()
    expected = bound.item()
    assert previous >= expected - 1e-10 and expected >= score_bound(*layer) - 1e-10
    assert previous == pytest.approx(expected, rel=1e-7, abs=1e-7)


def test_integer_exact_and_reject():
    from src.diagonal_bound import quantized, upper

    layer = random_layer(1, 1, 3, 2)
    e, conv, score = layer
    with torch.no_grad():
        for module in (e.layer_norm, conv, score.linear1, score.linear2):
            module.weight.fill_(1)
            module.bias.fill_(-2)
    num, den = upper(layer, 4)
    assert num == (25 * 3 + 2 + 2 + 2) * den
    for precision in (True, 0, 1.1, 33):
        with pytest.raises(ValueError):
            upper(layer, precision)
    for bad in (torch.inf, torch.nan, 2**59):
        with pytest.raises(ArithmeticError):
            quantized(torch.tensor([bad]), 4)
    conv.groups = 2
    with pytest.raises(ValueError):
        upper(layer)
