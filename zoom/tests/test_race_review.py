import numpy as np
import pytest

from src.race import nominees
from src.race_review import VIEWS, Linear, features, regress, select, update


@pytest.mark.parametrize("seed", range(64))
def test_purchases(seed):
    r = np.random.default_rng(seed)
    a = r.normal(size=(7, 512))
    w = r.integers(5, 400, a.shape)
    k = nominees(a)
    z = r.normal(size=k.shape)
    for width in VIEWS:
        pos = select(k, width)
        addr = np.take_along_axis(k, pos, 1)
        if width == "initial":
            assert (addr == np.arange(32)).all()
        else:
            assert np.array_equal(addr, k[:, :width])
        paid = np.take_along_axis(z, pos, 1)
        raw = features(a, w, addr, paid)
        ix = r.permutation(pos.shape[1])
        new = features(a, w, addr[:, ix], paid[:, ix])
        assert np.allclose(new, raw[:, ix], atol=1.0e-6)
        denied = np.ones(z.shape, bool)
        denied[np.arange(len(a))[:, None], pos] = False
        hidden = z.copy()
        hidden[denied] = np.nan
        assert np.array_equal(features(a, w, addr, np.take_along_axis(hidden, pos, 1)), raw)
        adjusted = update(a, addr, paid)
        delta = np.zeros_like(a)
        np.put_along_axis(delta, addr, paid, 1)
        assert np.allclose(adjusted, a + delta)


@pytest.mark.parametrize("seed", range(16))
def test_offset(seed, tmp_path):
    r = np.random.default_rng(seed)
    x = r.normal(size=(1500, 3))
    a = r.normal(size=len(x))
    y = r.uniform(size=len(x)) < 1.0 / (1.0 + np.exp(-a - x[:, 0] + 0.5 * x[:, 2]))
    betas = regress(x, a, y, r.uniform(0.5, 1.2, size=len(x)), penalty=3.0)

    def cost(p):
        return np.logaddexp(p, 0) - y * p

    assert cost(a + betas.change(x)).mean() < cost(a).mean() - 0.03
    betas.dump(tmp_path / "linear.npz")
    test = Linear.load(tmp_path / "linear.npz")
    assert np.array_equal(betas.change(x), test.change(x))
    assert np.isfinite(test.change(x * 1.0e5)).all()


def test_invalid():
    x = np.arange(128)[None, :]
    with pytest.raises(ValueError):
        select(x, 8)
    with pytest.raises(ValueError):
        select(x[:, :96] + 2, "initial")
    with pytest.raises(ValueError):
        select(x[:, :96], 20)
    with pytest.raises(ValueError):
        features(x, x + 1, [[1, 1]], [[1, 2]])
    with pytest.raises(ValueError):
        features(x, x + 1, [[1, 2]], [[np.nan, 2]])
    with pytest.raises(ValueError):
        update(x, [[1, 1]], [[1, 2]])
    with pytest.raises(ValueError):
        update(x, [[1, 2]], [[1, np.inf]])
