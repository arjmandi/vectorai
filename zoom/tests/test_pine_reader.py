import numpy as np
import pytest


@pytest.mark.parametrize("retained", [1.0, 0.5, 0.0001])
def test_lost_mass(retained):
    mx = pytest.importorskip("mlx.core")
    from src.pine_reader import loss

    with mx.stream(mx.cpu):
        y = mx.array([[[0.3, 0.4], [1.0, -2.0], [10.0, 9.0]]])
        live = mx.array([[True, True, False]])
        label = mx.array([[-1, -1]])
        p = mx.softmax(y[:, :2] / 1.35, axis=1) * retained
        prob = mx.concatenate((p, mx.zeros((1, 1, 2))), axis=1)
        z = loss(y, y, prob, live, label)
        assert abs(z.item()) < 1.0e-6
        g = mx.grad(loss)(y, y, prob, live, label)
        assert np.abs(np.asarray(g)).max() < 1.0e-6
        target = mx.array([[0, 0]])
        assert loss(y, y, prob, live, target).item() > 0


def test_gradients():
    mx = pytest.importorskip("mlx.core")
    from src.pine_reader import loss

    with mx.stream(mx.cpu):
        y = mx.array([[[1.0, 0.0], [2.0, -3.0], [0.5, 1.0]]])
        truth = mx.zeros_like(y)
        ok = mx.array([[True, True, False]])
        p = mx.array([[[0.25, 0.25], [0.5, 0.5], [0.0, 0.0]]])
        mark = mx.array([[1, 0]])
        gradient = np.asarray(mx.grad(loss)(y, truth, p, ok, mark))
        assert np.isfinite(gradient).all() and not gradient[:, 2].any()
        v = np.asarray(y)
        for i in range(2):
            for j in range(2):
                step = np.zeros_like(v)
                step[0, i, j] = 0.002
                scores = [loss(mx.array(v + s * step), truth, p, ok, mark).item() for s in (-1, 1)]
                assert abs(gradient[0, i, j] - (scores[1] - scores[0]) / 0.004) < 0.0002


@pytest.mark.parametrize("seed", range(6))
def test_tiers(seed):
    mx = pytest.importorskip("mlx.core")
    from test_rowan_field import tiny

    from src.pine import Layout, visible
    from src.pine_reader import infer
    from src.rowan import Input
    from src.split import embed, layers

    with mx.stream(mx.cpu):
        pack = Input.make([([4, 3], [5, 4, 7, 8, 2, 6, 9, 10, 9, 18]), ([9, 17, 14], [1, 2, 3])])
        mask = visible(pack.length)
        cost = np.random.default_rng(seed).integers(0, 3, size=mask.shape) * mask
        cost[:, 0] = 2
        model = tiny(mx, seed)
        for z in (2 * mask, cost):
            policy = Layout.make(pack, z)
            x = infer(model, *map(mx.array, policy.inputs()))
            y = policy.scatter(np.array(x))
            # Directly gate key availability at each layer without moving any rows.
            rows = pack.valid & ~pack.doc
            a = rows.copy()
            a[pack.doc] = (z >= 1)[mask]
            b = rows | policy.keep
            h = embed(model, mx.array(pack.ids), mx.array(pack.types), mx.arange(pack.ids.shape[1]))
            u = layers(model, h, mx.array(a), 0, 6)
            v = layers(model, u, mx.array(b), 6, 12)
            full = np.array(model.linear(v, "qa_outputs"))
            np.testing.assert_allclose(full[b], y[b], atol=5.0e-6)
