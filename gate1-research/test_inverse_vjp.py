"""Directional derivatives, cross-position support and a linear special case."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from inverse_vjp import adjoint, candidate_scores, differentiable
from surface_public import WINDOW, D


class Input(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.word_embeddings = torch.nn.Embedding(3, D)
        torch.nn.init.zeros_(self.word_embeddings.weight)

    def forward(self, inputs_embeds, position_ids):
        return inputs_embeds + position_ids[:, :, None] * 0.001


class Interaction(torch.nn.Module):
    def forward(self, x, attention_mask):
        weights = torch.softmax(attention_mask[:, 0], dim=-1)
        return (x + 0.5 * (weights @ x),)


def net():
    encoder = SimpleNamespace(layer=[Interaction()])
    return SimpleNamespace(embeddings=Input(), encoder=encoder)


def test_displacement():
    v = np.array([[0.0, 0.0], [3.0, -4.0], [1.0, 0.0], [0.0, -1.0]])
    scores = candidate_scores(v[:1], v, v[[1]])
    assert scores[0, 0] == -np.inf
    np.testing.assert_allclose(scores[0, 1:], [1.0, 0.6, 0.8])


def test_window_break():
    m = SimpleNamespace(roberta=net(), training=False)
    x = np.zeros((WINDOW + 1, D), "f4")
    y = differentiable(m.roberta, torch.tensor(x)).numpy()
    target = y.copy()
    target[0, 1] += 1.0
    g, z = adjoint(m, x, target)
    np.testing.assert_array_equal(y, z)
    assert g[0, 1] > 1.0
    assert g[WINDOW - 1, 1] == pytest.approx(0.5 / (WINDOW + 2))
    assert np.count_nonzero(g[-1]) == 0


def test_cross_directional():
    rng = np.random.default_rng(74472)
    x = rng.normal(size=(11, D)).astype("f4")
    y = rng.normal(size=x.shape).astype("f4")
    model = SimpleNamespace(roberta=net(), training=False)
    v = rng.normal(size=x.shape).astype("f4")

    def score(a):
        u = differentiable(model.roberta, torch.tensor(a)).numpy()
        return 0.5 * np.sum((y - u) ** 2, dtype="f8")

    eps = 0.005
    estimated = (score(x - eps * v) - score(x + eps * v)) / (2 * eps)
    gradient, _ = adjoint(model, x, y)
    assert estimated == pytest.approx(float((gradient * v).sum()), abs=0.008)


@pytest.mark.parametrize("n", [0, WINDOW * 8 + 1])
def test_bad_width(n):
    with pytest.raises(ValueError):
        differentiable(net(), torch.zeros(n, D))
