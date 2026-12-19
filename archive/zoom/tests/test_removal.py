import numpy as np
import pytest

from src.removal import assign, quantize, remaining, remove


def test_pieces():
    offsets = [(0, 0), (0, 3), (3, 4), (1, 5), (5, 6), (6, 12), (12, 13), (0, 0)]
    index, n = assign("fast  + slow", offsets, 1)
    assert n == 3
    assert list(index) == [-1, 0, 0, 0, -1, 1, 2, -1]
    with pytest.raises(ValueError):
        assign(" ", [(0, 1)])
    with pytest.raises(ValueError):
        assign("a", [(1, 0)])


@pytest.mark.parametrize("seed", range(77))
def test_time(seed):
    rng = np.random.default_rng(seed)
    q = rng.normal(size=31) * 2
    v = rng.normal(size=(31, 6))
    word = rng.random(31) < 0.25
    word[0] = True
    word[1] = False
    p = np.exp(q) / np.exp(q).sum()
    m = p @ v
    a = p[word].sum()
    u = p[word] @ v[word] / a
    for t in (0, 0.1, 1, 3, 7, 90, np.inf):
        damp = np.exp(np.where(word, q - t, q))
        pp = damp / damp.sum()
        mass = remaining(a, t)
        assert mass == pytest.approx(pp[word].sum())
        y = m + (mass - a) * (u - m) / (1 - a)
        np.testing.assert_allclose(y, pp @ v, atol=2e-10)
    norm = a * np.linalg.norm(u - m) / (1 - a)
    assert np.linalg.norm(y - m) == pytest.approx(norm)
    assert remaining(a, np.inf) == 0


@pytest.mark.parametrize("seed", range(21))
def test_all_removals(seed):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(5, 41)) * [1, 3, 5, 8, 50][seed % 5]
    v = rng.normal(size=(5, 41, 9))
    ids = np.r_[-1, np.arange(7), rng.integers(7, size=33)]
    z = remove(torch.tensor(x, dtype=torch.float64), torch.tensor(v), torch.tensor(ids), 9)
    for i in range(9):
        ok = ids != i
        skip = x[:, ok]
        p = np.exp(skip - skip.max(1, keepdims=True))
        y = (p / p.sum(1, keepdims=True))[:, None, :] @ v[:, ok]
        change = np.linalg.norm(y[:, 0] - z.head.numpy(), axis=1)
        np.testing.assert_allclose(z.movement[i].numpy(), change, atol=1e-10)
    assert torch.all(z.movement[-1] == 0)


def test_one_head_tied_values_and_quantization():
    x = np.arange(360).reshape(18, 20) / 31
    x[:, 1] = 0
    code, scale = quantize(x)
    assert (np.abs(code * scale - x) < 0.501 * scale + 1e-7).all()
    assert not np.any(code[:, 1])
    torch = pytest.importorskip("torch")
    w = torch.tensor([[0.0, 12.0, 74.0]])
    v = torch.ones((1, 3, 7))
    hold = torch.tensor([-1, 0, 1])
    res = remove(w, v, hold, 2)
    assert res.retries == 1
    assert torch.all(res.movement == 0)
    with pytest.raises(ValueError):
        remove(w, v, torch.tensor([0, 0, 0]), 2)
    with pytest.raises(ValueError):
        remaining(-1, 5)
