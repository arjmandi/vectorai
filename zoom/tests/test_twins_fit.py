import numpy as np
import pytest
import torch

from src.twins_fit import LR, WARM, Trainer, background, requests, seeds, step_size
from src.twins_means import Panel
from src.twins_model import LOSSES, Flow, faces, loss


def test_learning():
    assert step_size(1, 600) == LR / WARM
    assert step_size(WARM, 600) == LR
    assert step_size(600, 600) == pytest.approx(0.1 * LR)
    for i, n in ((0, 600), (1, 3), (601, 600)):
        with pytest.raises(ValueError):
            step_size(i, n)
    f = np.bincount(requests(67179))
    assert f[:1643].min() == f.max() == 8 and np.all(f[1643:] == 1)
    assert f.sum() == 78680
    for doc in (True, False):
        a, b, c, d = seeds(doc)
        e, u, v, w = seeds(doc)
        assert e == a
        for rng, other in ((b, u), (c, v), (d, w)):
            np.testing.assert_array_equal(rng.permutation(16), other.permutation(16))


def test_background():
    rng = np.random.default_rng(16)
    p = Panel(np.ones(900, "H"), np.zeros((900, 96), "e"), np.arange(301) * 3)
    q = background({0: p, 1: p}, rng)
    assert len(q.size) == 512 and len(q.ids) == 512 * 3


@pytest.mark.parametrize("document", [False, True])
def test_winner(document):
    # First probe is the only requested direction. A change of edge can
    # preserve the maximum exactly, while incurring a positive face loss.
    p = torch.tensor([[[1.0, 2.0]]], requires_grad=True)
    t = torch.tensor([[[2.0, 0.0]]])
    a = torch.eye(2).unsqueeze(0)
    if document:
        p = p.transpose(1, 2).detach().requires_grad_()
        t = t.transpose(1, 2)
        a = torch.ones(1, 1, 1)
    keep = torch.ones(p.shape[:2], dtype=torch.bool)
    avail = torch.ones(a.shape[:2], dtype=torch.bool)
    v, h, g, s = faces(p, t, keep, a, avail, document)
    assert (float(v.detach()), float(h.detach()), float(g.detach()), float(s)) == (
        0.0,
        0.0,
        1.0,
        1.0,
    )
    g.backward()
    np.testing.assert_array_equal(p.grad.numpy().ravel(), [-1.0, 1.0])


@pytest.mark.parametrize("doc", [True, False])
@pytest.mark.parametrize("mode", LOSSES)
def test_step(doc, mode):
    torch.manual_seed(735)
    b, n = 3, 32
    x = torch.randn(b, n, 192) * 0.05
    y = torch.nn.functional.normalize(torch.randn(b, n, 96), dim=-1)
    z = torch.nn.functional.normalize(torch.randn(4, n, 96), dim=-1)
    mask = torch.ones(b, n, dtype=torch.bool)
    vis = torch.ones(4, n, dtype=torch.bool)
    mask[0, -2:] = False
    vis[1, -1] = False
    role = Flow(doc, width=16, heads=2)
    s = Trainer(role, torch.empty(0), mode, 500)
    value = s.update((x, mask, y, mask, z, vis))
    assert np.isfinite(value[1]) and value[1] > 0 and s.current == 1
    zero, _ = loss(mode, y, y, mask, z, vis, doc)
    assert float(zero) == 0
    q = role(x, mask)
    x[0, -1] = 10
    check = role(x, mask)
    torch.testing.assert_close(q[mask], check[mask])
    if doc:
        y[0, -1] = 1.0
        f = loss(mode, q.detach(), y, mask, z, vis, doc)[0]
        y[0, -1] = -1.0
        g = loss(mode, q.detach(), y, mask, z, vis, doc)[0]
        torch.testing.assert_close(f, g)
