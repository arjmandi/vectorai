import pytest

pytest.importorskip("torch")

import torch

from src.absence import Request
from src.absence_basis import Basis, pattern


def test_pattern():
    assert pattern(Request("Nina Lu", "This sentence.", "Who is Nina Lu?")) == "Who is X?"


@pytest.mark.parametrize("kind", ("flow", "local", "joint"))
def test_read(kind):
    torch.set_num_threads(1)
    torch.manual_seed(8588)
    m = Basis(kind, width=8, depth=2, rank=8).eval()
    ids = torch.randint(1, 800, (3, 6))
    shape = torch.tensor([[1, 2, 3, 4, 3, 2], [1, 2, 4, 2, 0, 0], [1, 2, 3, 4, 2, 0]])
    q = torch.randn(3, 384)
    with torch.inference_mode():
        direct = m(ids, shape, q)
        h = m.question(q)
        if kind == "joint":
            with pytest.raises(ValueError):
                m.write(ids, shape)
            source = m.write(ids, shape, h)
        else:
            with pytest.raises(ValueError):
                m.write(ids, shape, h)
            source = m.write(ids, shape)
            new = torch.randn(3, 384)
            assert torch.allclose(m.read(source, m.question(new)), m(ids, shape, new))
        assert torch.allclose(direct, m.read(source, h))
        m.compile_table()
        assert torch.allclose(direct, m(ids, shape, q), atol=5.0e-6)
    m.train()
    assert m.cache is None
