import numpy as np
import pytest

from src.tangent import Memory, response
from src.tangent_grid import solution

torch = pytest.importorskip("torch")
from src.tangent_clock import Service, crossover  # noqa: E402


@pytest.mark.parametrize("kind", ["source", "plain", "padded", "numeric"])
@pytest.mark.parametrize("block", [1, 7, 32])
def test_direct_full_and_grid(kind, block):
    rng = np.random.default_rng(116)
    query = rng.normal(size=(11, 3, 7)).astype("f")
    heads = []
    outputs = []
    for j in range(3):
        n = 17 + j if kind == "padded" else 17
        m = Memory(
            rng.normal(size=(n, 7)),
            np.zeros(n) if kind == "source" else rng.normal(size=n),
            rng.normal(size=(n, 7)),
        ).cast()
        heads.append(m)
        q = query[:, j]
        if kind == "numeric":
            x = q.astype(float) @ m.k.T / np.sqrt(7)
            p = solution(x.max(axis=1, keepdims=True) - x, m.b, 32)[0]
            y = p @ m.v
        else:
            y = response(q, m).y
        outputs.append(y)
    model = Service.build(heads, kind == "source", kind == "numeric")
    out = model(torch.from_numpy(query.reshape(11, -1)), block)
    assert out.is_contiguous()
    np.testing.assert_allclose(out.numpy(), np.hstack(outputs), atol=5.0e-6)
    assert model.size == 3 * 4 * max(len(m.k) for m in heads) * (14 + int(kind != "source"))
    with pytest.raises(ValueError):
        model(torch.empty(1, 17))


def test_writing_discount():
    assert crossover(100, 30, 1, 80, 10_000) == 19800
    assert crossover(10, 30, 1, 56, 10_000) == 3462
    assert crossover(10, 30, 1, 26, 10_000) is None
    assert crossover(10, 26, 1, 26, 10_000) is None
    with pytest.raises(ValueError):
        crossover(-1, 0, 1, 2, 1000)
