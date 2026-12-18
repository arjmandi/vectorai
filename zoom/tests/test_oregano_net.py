from itertools import product

import numpy as np
import pytest

from src.oregano import ARMS, SIZE, roles
from src.oregano_reference import exhaustive, parts, reference


@pytest.fixture
def device():
    mx = pytest.importorskip("mlx.core", exc_type=ModuleNotFoundError)
    from src import oregano_net

    with mx.stream(mx.cpu):
        yield mx, oregano_net


def test_causal_sum_for_short_and_long_sequences(device):
    mx, net = device
    rng = np.random.default_rng(411)
    for n in (1, 2, 8, 14, 16, 24, 29, 30, 31, 40, 256):
        x = rng.random((3, 4, n)).astype("f")
        y = np.stack([x[..., max(0, j - 29) : j + 1].sum(-1) for j in range(n)], axis=-1)
        assert np.allclose(net.rolling(mx.array(x)), y, rtol=1e-6, atol=1e-6)


def test_all_close_and_continue_states(device):
    mx, net = device
    rng = np.random.default_rng(406)
    for n in (4, 7):
        d = rng.uniform(-2, 2, size=(n, 4))
        for t in product(range(2), repeat=4 if n == 4 else 0):
            mask = np.ones((n, 2), bool)
            if t:
                mask[:2] = np.reshape(t, (2, 2))
            expected = exhaustive(d, mask)
            assert np.allclose(parts(d, mask), expected, rtol=1e-12, atol=1e-12)
            y = net.partition(mx.array(d), mx.array(mask))
            assert np.allclose(y, expected, rtol=1e-5, atol=1e-6)


def test_loss_gradient_order_padding_and_inactive_crops(device):
    mx, net = device
    rng = np.random.default_rng(133)
    z = rng.uniform(-1, 1, size=(3, 4, 36, SIZE))
    masks = np.zeros((*z.shape[:-1], 2), bool)
    masks[:, :3, 2:33] = True
    target = np.zeros_like(z[..., :4], bool)
    target[0, 0] = roles([(2, 31)], 36)
    target[2, 1] = roles([(3, 4), (5, 5), (21, 26)], 36)
    num = target.sum((-1, -2)).astype("i") // 2
    arrays = tuple(map(mx.array, (masks, target, num)))
    for weighted in (True, False):
        expected = reference(z, masks, target, num, weighted)
        y = np.asarray(net.losses(mx.array(z), *arrays, weighted))
        assert np.allclose(y, expected, rtol=1e-5, atol=1e-5)
    for i, mode in enumerate(ARMS):
        g = np.asarray(mx.grad(lambda x, mode=mode: net.objective(x, *arrays, mode))(mx.array(z)))
        assert np.isfinite(g).all() and not g[:, 3].any() and not g[:, :, 33:].any()
        assert not g[:, :, 1:, 4:].any()
        for _ in range(5):
            q = rng.normal(size=z.shape)
            h = 1e-5
            hi = reference(z + h * q, masks, target, num)[i]
            lo = reference(z - h * q, masks, target, num)[i]
            expected = np.average(hi - lo, weights=[1, 1, 3]) / (2 * h)
            assert abs((g * q).sum() - expected) < 3e-5


def test_float32_forward_range(device):
    mx, net = device
    for v in (-25.0, 25.0):
        z = np.full((1, 1, 256, SIZE), v)
        z[:, :, 0, :4] = 0
        z[:, :, 0, 4] = 0
        mask = np.ones((1, 1, 256, 2), bool)
        mask[:, :, 0] = False
        y = np.zeros_like(z[..., :4], bool)
        num = np.zeros((1, 1), "i")
        h = tuple(map(mx.array, (z, mask, y, num)))
        value = np.asarray(net.losses(*h))
        assert np.all(np.isfinite(value))
        assert np.allclose(value, reference(z, mask, y, num), rtol=1e-5, atol=1e-5)
        grad = mx.grad(lambda x, h=h: net.objective(x, *h[1:], "structured"))(h[0])
        assert np.isfinite(np.asarray(grad)).all()
