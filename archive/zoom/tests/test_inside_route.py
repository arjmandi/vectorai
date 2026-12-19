import numpy as np
import pytest

from src.inside_route import Exit, candidates, join, price, score_head


@pytest.mark.parametrize("seed", range(47))
def test_exits(seed):
    g = np.random.default_rng(seed)
    y = g.normal(size=(1 + seed, 6))
    y[:, 1] = g.integers(0, 200, len(y))
    y[:, 2] = y[:, 1] + g.integers(1, 10, len(y))
    y[:, 3] += 12
    y[:, 5] = abs(y[:, 5] * 4)
    x = y[:, 1:3].copy()
    x[::3] += 4
    for rule in candidates():
        active = rule.decide(y, x)
        if rule.way in ("never", "always"):
            assert np.all(active == (rule.way == "always"))
        else:
            for i, z in enumerate(y):
                assert bool(active[i]) == (
                    z[3] - 0.5 * z[4] >= rule.threshold
                    and z[5] >= rule.gap
                    and (rule.way == "strong" or i % 3 != 0)
                )
        v = y.copy()
        v[~active] = np.nan
        reply = g.normal(size=(np.count_nonzero(~active), 6))
        z = join(v, active, reply)
        np.testing.assert_array_equal(z[active], y[active])
        np.testing.assert_array_equal(z[~active], reply)
        with pytest.raises(ValueError):
            join(v, active, np.vstack([reply, g.normal(size=(1, 6))]))


def test_shape():
    x = np.arange(98, 134).reshape(3, 12)
    w = np.array([32, 100, 124])
    for layer in (4, 6, 8):
        a, b = price(x, layer, w)
        np.testing.assert_allclose(a + b, x.sum(1) + score_head(w))
    with pytest.raises(ValueError):
        price(x, 6, w[:-1])
    with pytest.raises(ValueError):
        Exit("unknown")
    with pytest.raises(ValueError):
        Exit().decide(np.ones((4, 6)), np.zeros((4, 2)))
