import numpy as np
import pytest

from src.gather import (
    BASE,
    JOINT,
    VIEWS,
    Map,
    Tokens,
    direct,
    matrix,
    normalized,
    pack,
    pick,
    trace,
)
from src.native import extension


@pytest.mark.parametrize("scale", [1, 4, 16, 64, 1000])
@pytest.mark.parametrize("box", [True, False])
@pytest.mark.parametrize("n", [1, 7, 84])
def test_gradient_and_force(n, scale, box):
    rng = np.random.default_rng(16 + scale)
    a = rng.random((8, n))
    k = matrix(n, scale, box)
    expected = (a.sum(0, keepdims=True) - a) @ k
    actual = trace(a, scale, box)
    assert np.allclose(actual, expected, rtol=0, atol=2e-10)

    def energy(x):
        e = x @ k @ x.T
        return (e.sum() - np.trace(e)) / 2

    delta = rng.normal(size=a.shape)
    h = 0.002
    finite = (energy(a + h * delta) - energy(a - h * delta)) / (2 * h)
    assert abs(finite - np.sum(delta * actual)) < 1e-6
    assert np.all(trace(a[:1], scale, box) == 0.0)
    bigger = a.copy()
    bigger[2] += 100
    assert np.max(abs(trace(bigger, scale, box)[2] - actual[2])) < 1e-9


@pytest.mark.parametrize("n,h", [(1, 1), (57, 1), (2, 2), (18, 9), (156, 15), (381, 22)])
def test_dense_summation_and_sign(n, h):
    rng = np.random.default_rng(832)
    a = rng.uniform(-1.0, 1.0, (5, h + 2, n + 3)).astype("f")
    gate = rng.uniform(0.01, 2.0, (5, h + 2)).astype("f")
    a[0, :, :n] = -abs(a[0, :, :n])
    a[1, :, :n] = -0.58
    a[2, :, 0] = 1.0
    a[:, h:, :] = np.nan
    a[:, :, n:] = np.nan
    gate[:, h:] = np.nan
    u, v = n // 3, 2 * n // 3 + 1
    shapes = np.tile([h, n, u, v], (5, 1))
    all_stats = extension("gather").analyze(a, gate, shapes, -1)
    assert all_stats[0, 0] < 0
    for i, rec in enumerate(all_stats):
        z = direct(a[i, :h, :n], gate[i, :h], u, v)
        assert np.allclose(rec, z, rtol=0, atol=1.0e-7)
    for k in range(4):
        stats = extension("gather").analyze(a, gate, shapes, k)
        assert np.array_equal(stats[:, :BASE], all_stats[:, :BASE])
        if k:
            ts = slice(BASE + (k - 1) * JOINT, BASE + k * JOINT)
            assert np.array_equal(stats[:, ts], all_stats[:, ts])


def test_agreement_with_torch_and_storage(tmp_path):
    torch = pytest.importorskip("torch", exc_type=ModuleNotFoundError)
    save_file = pytest.importorskip("safetensors.torch", exc_type=ModuleNotFoundError).save_file
    from src.gather_train import Projector, match

    torch.manual_seed(55)
    net = Projector().eval()
    file = tmp_path / "test.safetensors"
    save_file(net.state_dict(), str(file))
    proj = Map(file)
    x = torch.randn(109, 384).half()
    with torch.inference_mode():
        q, w = net.project(x.float(), True)
        d = net.project(x.float(), False)
    u, g = proj.forward(x.numpy(), True)
    y = proj.forward(x.numpy())
    assert np.allclose(u, q.numpy(), atol=5.0e-7)
    assert np.allclose(g, w.numpy(), atol=5.0e-7)
    assert np.allclose(y, d.numpy(), atol=5.0e-7)
    short = pack(y)
    assert short.nbytes == 109 * 64
    z = normalized(short)
    assert np.max(np.linalg.norm(z - y, axis=1)) <= 8 / 127
    with pytest.raises(ValueError):
        pack(np.zeros((3, 64)))
    with pytest.raises(ValueError):
        normalized(np.zeros((1, 64)))
    # Signs and completely masked high-scoring specials.
    a = torch.zeros(1, 1, 64)
    a[:, :, 0] = 1.0
    v = torch.stack((-a[0], a[0]), dim=1)
    result = match(a, torch.ones((1, 1)), v, torch.tensor([[True, False]]))
    assert result.item() == -7.0


def test_respects_ragged_layout():
    rng = np.random.default_rng(198)
    ids = np.arange(24).reshape(3, 8)
    qp = np.array([0, 5, 12, 16])
    dp = np.r_[0, np.cumsum(rng.integers(10, 30, len(ids.ravel())))]
    q = normalized(rng.normal(size=(qp[-1], 64)))
    d = normalized(rng.normal(size=(dp[-1], 64)))
    g = rng.uniform(0.1, 2.0, qp[-1]).astype("f")
    y = dict(
        lengths=np.diff(dp)[ids], question=np.diff(qp), head=np.broadcast_to([1, 4], (3, 8, 2))
    )
    t = Tokens(q, g, qp, d, dp)
    z = t.analyze(y, ids)
    for view in VIEWS:
        z1 = t.analyze(y, ids, view, block=3)
        assert np.allclose(pick(z1, view), pick(z, view), atol=1e-5)
    for i, j in np.ndindex(ids.shape):
        a, b = slice(*qp[i : i + 2]), slice(*dp[ids[i, j] : ids[i, j] + 2])
        assert np.allclose(z[i, j], direct(q[a] @ d[b].T, g[a], 1, 4), atol=1e-5)
    with pytest.raises(ValueError):
        t.analyze(y, ids + 1000)
    with pytest.raises(ValueError):
        trace(q, 0)
    with pytest.raises(ValueError):
        trace(q * float("inf"), 5)


def test_separated_queries_and_alternatives():
    pytest.importorskip("torch", exc_type=ModuleNotFoundError)
    from src.gather_train import rotate

    rng = np.random.default_rng(93215)
    addresses = np.tile(np.arange(8), (12, 1))
    truth = np.arange(12)
    z = rotate(addresses, truth, rng)
    assert np.array_equal(z[:, 0], truth)
    assert z[0, 1] == 1 and np.all(z[1:, 1] == 0)
    assert (np.diff(np.sort(z, axis=1), axis=1) > 0).all()
    with pytest.raises(ValueError):
        rotate(addresses * 0, truth, rng)
