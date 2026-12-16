"""Independent propagation, derivative, symmetry, sampling and degenerate cases."""

import numpy as np
import pytest

from src.influence import (
    ALPHA,
    CHANNELS,
    WIDTH,
    Index,
    dense,
    exchange,
    input_channels,
    normalize,
    signals,
    transmit,
)
from src.influence_features import compose, draw, reports, unary


@pytest.mark.parametrize("a", [0.0, 0.2, ALPHA, 0.999])
@pytest.mark.parametrize("size", [0, 1, 7, 13, 48])
def test_solve(size, a):
    rng = np.random.default_rng(size)
    graph = rng.integers(0, 4, (35, size))
    graph[2] = 0
    b = normalize(graph)
    active = rng.choice(len(b), 24, replace=False)
    h = np.zeros((len(b), 4))
    h[active] = rng.normal(size=(len(active), 4))
    factors = exchange(b, a)
    result = transmit(b, factors, h[active], active)
    np.testing.assert_allclose(result, dense(b, h, a), atol=2e-12)
    assert np.linalg.eigvalsh(b @ b.T).max() <= 1 + 1e-12
    assert np.all(result[2] == 0)
    row = active[0]
    h[row] += 100
    again = transmit(b, factors, h[active], active)
    np.testing.assert_allclose(result[row], again[row], atol=2e-12)


def test_dynamics():
    rng = np.random.default_rng(328)
    b = normalize(rng.integers(0, 4, (26, 9)))
    p = b @ b.T
    z = np.zeros_like(p)
    for _ in range(512):
        z += 0.5 * (-z + ALPHA * p @ z + (1 - ALPHA) * p)
    w, diag = exchange(b, ALPHA)
    np.testing.assert_allclose(z, w @ b.T, atol=2e-12)
    np.testing.assert_allclose(z.diagonal(), diag, atol=2e-12)


@pytest.mark.parametrize("n", [8, 24, 48, 64, 96])
def test_graph(n):
    docs = ["Alice found a room", "Rose in a green room", "Alice and a red rose", "Alice"] * 35
    index = Index(docs)
    rng = np.random.default_rng(29)
    ids = np.arange(len(docs))
    s = rng.normal(size=len(ids))
    role = rng.normal(size=(len(ids), 4))
    active = np.argsort(-s)[:n]
    z = rng.uniform(-2, 10, len(active))
    graph = index.graph("What did Alice find?", ids, s)
    assert graph.cheap.shape == (len(ids), 10)
    transfers = graph.transfers(s, role, active, z)
    for x in transfers.values():
        assert x.shape == (len(ids), WIDTH)
    assert not np.array_equal(transfers["field"], transfers["one"])
    assert not np.array_equal(transfers["field"], transfers["broken"])
    h = input_channels(s[active], role[active], z)
    assert h.shape == (len(active), CHANNELS)
    sender = active[n // 2]
    z[n // 2] += 100
    changed = graph.transfers(s, role, active, z)
    np.testing.assert_allclose(transfers["field"][sender], changed["field"][sender], atol=1e-7)
    np.testing.assert_allclose(transfers["one"][sender], changed["one"][sender], atol=1e-7)
    assert not np.array_equal(changed["field"], transfers["field"])
    permutation = rng.permutation(len(ids))
    graph2 = index.graph("What did Alice find?", ids[permutation], s[permutation])
    np.testing.assert_allclose(graph.b[permutation], graph2.b)
    np.testing.assert_allclose(graph.cheap[permutation], graph2.cheap)


def test_empty_graph():
    index = Index(["The and a", "I am a", "Nothing", "No"])
    g = index.graph("What is it?", np.arange(4), np.zeros(4))
    assert g.b.shape == (4, 0)
    result = g.transfers(np.zeros(4), np.ones((4, 4)), np.arange(2), np.ones(2))
    np.testing.assert_array_equal(result["one"], result["field"])
    with pytest.raises(ValueError):
        g.transfers(np.zeros(4), np.ones((4, 4)), np.array([2, 2]), np.ones(2))


def test_sampling():
    rng = np.random.default_rng(334)
    s = rng.normal(size=(8, 512))
    hits = np.zeros(s.shape, bool)
    hits[:, [7, 10, 99]] = True
    a, b, w = draw(s, hits, 20)
    p = np.zeros(s.shape)
    p[a, b] = w
    assert np.all(p[hits] == 1)
    assert np.all(np.take_along_axis(p, np.argsort(-s, axis=1)[:, :32], axis=1) == 1)
    assert np.all(np.isin(p, [0, 1, 10]))
    assert np.all(((p > 0).sum(1) >= 80) & ((p > 0).sum(1) <= 83))
    for k, j in zip(draw(s, hits, 20), (a, b, w), strict=True):
        np.testing.assert_array_equal(k, j)


def test_inputs():
    rng = np.random.default_rng(3)
    s = rng.normal(size=(10, 512))
    ids = np.tile(np.arange(512), (10, 1))
    w = ids + 2
    k = np.argsort(-s, axis=1)[:, :8]
    role = rng.normal(size=(*s.shape, 4))
    main = unary(s, w, ids, role)
    obs = reports(s, w, k, s[:, :8])
    values = obs[:, :, 10]
    assert np.all(values.sum(1) == 8)
    assert not obs[:, :, 11:][values == 0].any()
    assert np.all(np.take_along_axis(values, k, axis=1) == 1)
    graph = np.zeros((512, 10), "f")
    signal = signals(np.ones((512, 9)), role[0])
    x = compose(main[0], obs[0], graph)
    y = compose(main[0], obs[0], graph, signal)
    np.testing.assert_array_equal(x, y[:, : x.shape[1]])
    assert x.dtype == y.dtype == np.float32


@pytest.mark.parametrize("bad", [-0.2, 1.0, 2.0, np.nan])
def test_invalid(bad):
    with pytest.raises(ValueError):
        exchange(np.ones((4, 2)), bad)
    with pytest.raises(ValueError):
        normalize(np.array([[np.nan]]))
