import numpy as np
import pytest
from budget import Panel, encode_network
from lexical_fit import HALO, select, subset
from lexical_train import pack_mask
from network import forward, initialize, python_params
from record import STEPS, grid, restore
from static import rrse


def panel():
    rng = np.random.default_rng(591)
    x = grid(527, 24)
    y = rng.normal(size=x.shape)
    return Panel("test", x, y, x, y, 1, len(y[0]))


@pytest.mark.parametrize("kind", ["flow", "sine", "tanh"])
def test_subset_matches_full(kind):
    p = panel()
    s = p.spec(kind, 4, m=32)
    w = initialize(s, p, 95)
    wire = encode_network(s, python_params(w), 1600)
    idx = subset(p.sites)[:, HALO:-HALO].ravel()
    np.testing.assert_allclose(
        select(wire, p), rrse(p.y[:, idx], restore(wire)[:, idx]), atol=2e-12
    )


def test_periodic_crop_state_and_grad():
    import mlx.core as mx

    assert HALO == STEPS * 4
    p = panel()
    s = p.spec("flow", 8, m=24)
    w = initialize(s, p, 52)
    ids = (np.arange(-5 - HALO, 72 + HALO) % p.sites).astype(np.int32)
    core = ids[HALO:-HALO]
    x = mx.array(p.x, mx.float32)
    y = mx.array(p.y[:, core], mx.float32)

    def full(params):
        return forward(params, x, s)[:, mx.array(core)]

    def cut(params):
        return forward(params, x[:, mx.array(ids)], s)[:, HALO:-HALO]

    np.testing.assert_allclose(np.array(full(w)), np.array(cut(w)), atol=1e-6)
    grads = [mx.grad(lambda u, fn=fn: mx.mean((fn(u) - y) ** 2))(w) for fn in (full, cut)]
    for key in w:
        np.testing.assert_allclose(
            np.array(grads[0][key]), np.array(grads[1][key]), rtol=3e-4, atol=2e-7
        )


def test_mask():
    m = pack_mask(np.random.default_rng(88), (18, 12))
    assert m.shape == (18, 12, 19)
    assert np.all(np.diff(m, axis=-1) <= 0)
    assert set(m.sum(axis=-1).ravel()) == {10, 11}
