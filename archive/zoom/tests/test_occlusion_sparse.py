import numpy as np
import pytest
import torch

from src.edge_reader import BLOCK, HEADS, Packed, Reader
from src.occlusion import cases, normalize
from src.occlusion_sparse import restrict, score


def test_selective():
    gen = torch.Generator().manual_seed(7)
    a, b = (torch.randn((8, HEADS * BLOCK), generator=gen) for _ in range(2))
    w = torch.randn((97, HEADS * BLOCK**2), generator=gen) / np.sqrt(HEADS * BLOCK**2)
    bias = torch.randn((97,), generator=gen)
    model = Reader.__new__(Reader)
    model.w = {"bilinear.weight": w.float(), "bilinear.bias": bias}
    ref = model.score(a, b)
    for n in (1, 32, 89):
        pos = np.arange(n) * 3 % 8
        rel = np.arange(n) * 13 % 96
        val = score(a, b, pos, rel, w.float(), bias)
        # A dense BLAS dot can reduce 49,152 products in a different order.
        # Independently check the sparse value against a high-precision reference.
        model64 = Reader.__new__(Reader)
        model64.w = {k: t.double() for k, t in model.w.items()}
        reference = model64.score(a.double(), b.double())[pos, rel]
        torch.testing.assert_close(val.double(), reference, rtol=1e-6, atol=2e-6)
        torch.testing.assert_close(ref[pos, rel].double(), reference, rtol=1e-5, atol=8e-5)
    with pytest.raises(ValueError):
        score(a, b, [6], [96], w, bias)


def test_pools():
    block = Packed(
        tuple(range(12)),
        ((2, 4, 8), (1, 5), (9,), (5, 9), ()),
        (-1, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, -1),
        12,
    )
    model = Reader.__new__(Reader)
    gen = torch.Generator().manual_seed(11)
    x = torch.randn((12, 8), generator=gen)
    a = torch.randn((3, 12, 12), generator=gen).softmax(-1)
    for k in cases(block):
        z, u = restrict(x, a, block, k)
        w, v = model.subjects(x[k.tokens], normalize(a, k.tokens), k.record.locations)
        torch.testing.assert_close(z, w, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(u, v, rtol=1e-6, atol=1e-6)
