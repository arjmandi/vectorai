import numpy as np
import pytest

from src.velocity_law import Fit, blocks, centered, fold, margin


@pytest.mark.parametrize("seed", range(56))
@pytest.mark.parametrize("method", ["state", "pair", "change", "logits"])
def test_direct(seed, method):
    rng = np.random.default_rng(seed + 4181)
    n = 2 + seed % 19
    d = 2 + seed % 27
    stop = 2 + seed % 7
    z = rng.normal(size=(n, 12, 4))
    a = rng.normal(size=(n, d))
    b = a + rng.normal(size=a.shape) * (0.05 if seed % 3 == 1 else 1)
    penalty = (1e-4, 0.03, 0.3, 2.0)[seed % 4]
    fit = Fit.prepare((a, b), z[:, :stop], method)
    compressed = fit.train(z, penalty)
    explicit = fit.train(z, penalty, steps=True)
    p, q = rng.normal(size=(2, 7, d))
    r = rng.normal(size=(7, stop, 4))
    f = compressed.predict((p, q), r)
    np.testing.assert_allclose(f, explicit.predict((p, q), r), atol=2e-8, rtol=0)
    np.testing.assert_allclose(f, fold(compressed).predict((p, q), r), atol=1e-10, rtol=0)
    np.testing.assert_allclose(f, compressed.predict((p, q), r + 4.0), atol=1e-10, rtol=0)
    x = blocks((a, b), z[:, :stop], method)
    v = blocks((p, q), r, method)

    def norm(features):
        out = []
        for xx, u in zip(x, features, strict=True):
            tx = xx - xx.mean(0)
            scale = np.sqrt(np.mean(np.sum(tx**2, axis=1)) * len(x))
            out.append((u - xx.mean(0)) / scale)
        return np.concatenate(out, axis=1)

    design = norm(x)
    for shift in (True, False):
        target = centered(z[:, -1])
        if shift:
            target -= centered(z[:, stop - 1])
        y = np.vstack((target - target.mean(0), np.zeros((design.shape[1], 4))))
        mat = np.vstack((design, np.sqrt(penalty) * np.eye(design.shape[1])))
        w = np.linalg.lstsq(mat, y, rcond=None)[0]
        expected = norm(v) @ w + target.mean(0)
        if shift:
            expected += centered(r[:, -1])
        estimate = fit.train(z, penalty, shift)
        np.testing.assert_allclose(expected, estimate.predict((p, q), r), atol=2e-8, rtol=0)
        assert estimate.elements == 4 * (1 + design.shape[1])


def test_constant():
    x = np.ones((5, 9))
    z = np.arange(100).reshape(5, 5, 4)
    for mode in ("state", "change", "pair", "logits"):
        f = Fit.prepare((x, x), z[:, :3], mode)
        assert np.allclose(f.train(z, 1).predict((x, x), z[:, :3]), centered(z[:, -1]))
        assert np.array_equal(margin(z), np.ones(z.shape[:2]))
        for bad in (0, -1.0, np.nan):
            with pytest.raises(ValueError):
                f.train(z, bad)
        with pytest.raises(ValueError):
            f.train(z[:, :3], 0.1)
        with pytest.raises(ValueError):
            f.train(z, 0.1, False, True)
