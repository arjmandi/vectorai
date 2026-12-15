import numpy as np
import pytest
import torch

from src.edge_data import pairs
from src.edge_reader import Packed
from src.occlusion import case, cases, normalize, recover, sparse


def test_address():
    block = Packed(
        tuple(range(10)), ((1,), (2, 4), (), (5,), (8,)), (-1, 0, 0, 0, 1, 1, 2, 2, 2, -1), 10
    )
    x, y, z = cases(block)
    assert x.tokens.tolist() == [0, 4, 5, 6, 7, 8, 9]
    assert x.entities.tolist() == [1, 3, 4]
    assert x.record.locations == ((1,), (2,), (5,))
    h, t = pairs(5)
    assert list(zip(h[x.rows].tolist(), t[x.rows].tolist(), strict=True)) == [
        (1, 3),
        (1, 4),
        (3, 1),
        (3, 4),
        (4, 1),
        (4, 3),
    ]
    assert y.record.locations == ((1,), (2,), (6,))
    assert z.record.locations == ((1,), (2, 4), (5,))
    with pytest.raises(ValueError):
        case(block, -1)
    with pytest.raises(ValueError):
        case(block, 4)


@pytest.mark.parametrize("seed", range(6))
def test_attention(seed):
    rng = np.random.default_rng(seed)
    scores = torch.as_tensor(rng.normal(size=(4, 6, 6)))
    kept = torch.tensor([0, 2, 3, 5])
    expected = scores[:, kept][:, :, kept].softmax(-1)
    torch.testing.assert_close(
        normalize(scores.softmax(-1), kept), expected, rtol=1e-14, atol=1e-15
    )


def test_keys():
    raw = np.full((20, 96), -10.0, "f")
    raw[3, 1] = 3
    raw[0, 5] = 0
    raw[8, 1] = -2
    rows = np.asarray([1, 3, 6, 8])
    z = raw[rows].copy()
    z[1, 1] = -15
    z[0, 23] = -1.5
    z[2, 16] = 1
    idx, value = sparse(raw, z, rows, 0, 12)
    assert value.tolist() == [-15, 1, -2]
    want = np.array([0, *idx, 9000])
    assert recover(idx, value, want).tolist() == [-100, -15, 1, -2, -100]
    assert recover(idx, value, want[::-1]).tolist() == [-100, -2, 1, -15, -100]
    assert sparse(raw, z, rows, 0, 0)[1].tolist() == [-1.5, -15, 1, -2]
    with pytest.raises(ValueError):
        recover(idx[::-1], value, want)
