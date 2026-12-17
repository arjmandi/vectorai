from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.azalea import SIGNALS, Owner, channels, encode, projection, shortlist
from src.azalea_device import Reader
from src.guten import Shelf


def tiny_net():
    # Deterministic two-head, three-layer CPU reader with a two-word local mask.
    width = 8
    cfg = dict(
        num_attention_heads=2,
        hidden_size=8,
        num_hidden_layers=3,
        pad_token_id=0,
        local_attention=4,
        global_attn_every_n_layers=2,
        layer_norm_eps=1e-5,
    )
    rng = torch.Generator().manual_seed(8522)
    w = {}

    def draw(name, r=width, c=width):
        w[name + ".weight"] = torch.randn((r, c), dtype=torch.float64, generator=rng) * 0.21

    def norm(k):
        w[k + ".weight"] = torch.ones(width, dtype=torch.float64)

    draw("embeddings.tok_embeddings", 48)
    for k in ("embeddings.norm", "final_norm", "n1"):
        norm(k)
    draw("d1")
    draw("d2", 1)
    for i in range(3):
        prefix = f"layers.{i}."
        norm(prefix + "attn_norm")
        norm(prefix + "mlp_norm")
        draw(prefix + "attn.Wqkv", 3 * width)
        draw(prefix + "attn.Wo")
        draw(prefix + "mlp.Wi", 2 * width)
        draw(prefix + "mlp.Wo")
    return Reader(cfg, w, project=4)


def sample():
    ids = np.arange(22).reshape((2, 11)) + 2
    valid = ids < 40
    valid[0, 4:] = False
    q = np.zeros_like(valid)
    q[:, 1:3] = True
    return ids, valid, q


def test_reverse_and_gauge():
    model = tiny_net()
    args = sample()
    score, val, _, zero, masked = model.run(*args)
    assert zero < 1e-12 and masked == 0
    assert np.all(np.abs(val[..., 4]) <= val[..., 5] + 1e-15)
    assert np.allclose(val.sum(1)[..., :3], 1.0)
    h = 1e-5
    for i, j in [(0, 3), (1, 4), (1, 2), (0, 10)]:
        u = np.zeros_like(args[0], float)
        u[i, j] = h
        empirical = (model.run(*args, u, False) - model.run(*args, -u, False)) / (2 * h)
        assert np.isclose(empirical[i], val[i, j, :, :, 4].sum(), atol=2e-8)
        assert empirical[1 - i] == 0
    assert np.allclose(score, model.run(*args, np.ones_like(u) * 4, False))


def test_padding_and_silent_tokens():
    net = tiny_net()
    z = sample()
    score, v, h, _, _ = net.run(*z)
    y, t, u, _, _ = net.run(*(a[:1, :4] for a in z))
    assert np.isfinite(v).all() and np.isfinite(h).all()
    np.testing.assert_allclose(score[:1], y)
    np.testing.assert_allclose(v[:1, :4], t)
    np.testing.assert_allclose(h[:1, :4], u)
    with pytest.raises(ValueError):
        net.run(*z, np.array([1]))
    with pytest.raises(ValueError):
        net.run(z[0], z[1], np.ones_like(z[1]))


def test_partition():
    shelf = Shelf.build(["At   dawn, no."])
    enc = SimpleNamespace(
        sequence_ids=[None, 0, None, 1, 1, 1, 1, 1, None],
        ids=[0, 1, 2, 3, 4, 5, 6, 7, 8],
        offsets=[(0, 0)] * 3 + [(0, 2), (2, 5), (5, 9), (9, 10), (10, 14), (0, 0)],
    )
    call = SimpleNamespace(left=0, right=3, length=9, encoding=enc)
    owner = Owner.from_call(shelf, call)
    assert owner.word.tolist() == [0, 1, 1, 1, 2] and owner.spaces == 1
    x = np.ones((9, 10, 6, 6))
    summary = owner.reduce(x, np.ones((9, 64)))
    direct, h, g = channels(summary)
    np.testing.assert_array_equal(g[:, 1, 0, 1], [1, 3, 1])
    assert np.all(direct[..., 3] == 1) and np.all(h == 1)
    assert [a.shape for a in encode([call], 0)] == [(1, 9)] * 3
    with pytest.raises(ValueError):
        channels(summary[:, :-1])


def test_fusion():
    data = {s: np.array([[1.0, 4, 5, 3], [2, 2, 2, 2]]) for s in SIGNALS}
    assert shortlist(data, 3).tolist() == [[2, 1, 3], [0, 1, 2]]
    assert np.array_equal(projection(81), projection(81))
    with pytest.raises(ValueError):
        shortlist(data, 8)
    with pytest.raises(ValueError):
        projection(9, 10)
