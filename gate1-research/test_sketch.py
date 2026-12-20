"""Rotation, adjoints, document-independent choices and paired inference checks."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from inverse_vjp import differentiable
from sketch_flow import residual
from sketch_geometry import Frame, conflicts, direct, sites, transform
from sketch_report import ARMS, DIRECT, DYNAMICS, TESTS
from sketch_wire import parse
from surface_public import D
from test_inverse_vjp import net


@pytest.mark.parametrize("k", [16, 32, 64, 128])
def test_transform(k):
    for mode in ("mixed", "axis"):
        q = transform(k, mode)
        np.testing.assert_allclose(q.T @ q, np.eye(k), atol=1.0e-12)
        np.testing.assert_array_equal(q, transform(k, mode))


def test_pair_update():
    q = np.array([[0.4, 0.5, 0.1], [0.5, 0.4, 0.1]])
    x = SimpleNamespace(positions=np.arange(2), pair=np.array([[1, 0], [0, 1]]))
    p = direct(q, x, np.eye(2), np.array([1.0, -1.0]))
    assert p.argmax(1).tolist() == [0, 0]
    np.testing.assert_allclose(p.sum(1), 1)
    np.testing.assert_array_equal(q[:, 2], p[:, 2])


def test_nonlocal_adjoint():
    rng = np.random.default_rng(411)
    m = net()
    x = torch.tensor(rng.normal(size=(6, D)).astype("f4"))
    u = torch.tensor(rng.normal(size=(6, D)).astype("f4"))
    axes = Frame(
        positions=np.array([1, 4]),
        pair=np.array([[0, 1], [1, 0]]),
        center=np.zeros((2, D)),
        axis=rng.normal(size=(2, D)) / np.sqrt(D),
    )
    b = transform(2, "mixed")
    s = np.array([1.0, -1.0])
    p = torch.tensor(axes.positions)
    origin = torch.tensor(axes.center, dtype=torch.float32)
    a = torch.tensor(axes.axis, dtype=torch.float32)
    g, loss = residual(
        m,
        x,
        p,
        origin,
        a,
        torch.tensor(b, dtype=torch.float32),
        torch.tensor(s, dtype=torch.float32),
    )

    def likelihood(y):
        z = axes.coordinates(differentiable(m, y).detach().numpy())
        return -np.logaddexp(0, -s * (b @ z)).sum()

    assert likelihood(x) == pytest.approx(loss, abs=1.0e-5)
    eps = 0.002
    fd = (likelihood(x + eps * u) - likelihood(x - eps * u)) / (2 * eps)
    assert float((u * g).sum()) == pytest.approx(float(fd), abs=2.0e-4)
    assert g[0].norm() > 0


def test_priority():
    q = np.array([[0.9, 0.05, 0.05], [0.45, 0.45, 0.1], [0.6, 0.4, 0.0]])
    u = q.copy()
    u[0] = [0.01, 0.04, 0.95]
    assert sites(q, 1)[0].tolist() == [1]
    i, p = conflicts(q, u, 2)
    assert i.tolist() == [0, 1] and p.tolist() == [[0, 2], [0, 1]]
    np.testing.assert_array_equal(i, np.unique(i))
    with pytest.raises(ValueError):
        transform(7, "mixed")
    with pytest.raises(ValueError):
        parse(bytes(32), {})


def test_comparison_set():
    assert len(DYNAMICS) == 3 and len(DIRECT) == 18 and set(DIRECT).isdisjoint(DYNAMICS)
    assert set(ARMS) == set(DIRECT) | set(DYNAMICS)
    assert TESTS == 88
