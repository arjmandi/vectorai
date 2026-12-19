import numpy as np
import pytest

from src.courier_stats import Panel, conclusion, reduce_articles, sample


def group(fee=1, loss=0):
    data = np.ones((20, 4, 8))
    data[:, :, -1] = 0
    data[:, :, 0] = 0.8
    data[:, 2, 0] = 0.6
    data[::2, :, 2] = 0
    data[1::2, :, 3] = 0
    data[:, 3, 3] *= 1 - loss
    cluster = np.repeat(np.arange(10), 2)
    timing = np.tile([8, 3, 1, fee], (5, 1))
    return reduce_articles(
        ("fixed8", "pass", "fail", "main"),
        cluster,
        np.arange(20) % 2 == 1,
        np.arange(20) % 2 == 0,
        data,
        timing,
        np.ones(4),
    )


def test_dominance_with_nonfree_setup():
    a, b = group(), group()
    rows, fx, res = conclusion([a, b], "main", draws=500)
    assert res["point"] and res["joint"] and res["quality_lower_pass"]
    assert res["fastest"] == "pass" and res["competitor_s"] == 32
    assert res["time_lower"] == 32 / 12
    assert res["late_n"] == 20 and res["hard_n"] == 20
    assert rows[-1]["service"] == 10 and rows[-1]["seconds"] == 12
    assert all(v["speed"] == v["family"] for v in fx)
    _, _, t = conclusion([group(1.6)], "main", draws=500)
    assert not t["point"] and not t["joint"] and t["quality_lower_pass"]
    _, _, q = conclusion([group(loss=0.02)], "main", draws=500)
    assert not q["quality_lower_pass"] and not q["point"]
    assert q["hard_lower"] < -0.01


@pytest.mark.parametrize("seed", range(12))
def test_identical_copies(seed):
    g = np.random.default_rng(seed)
    n = 31
    counts = np.tile([7.0, 3.0, 1.0], (n, 1))
    obs = np.repeat(g.random((n, 1, 8)), 3, axis=1)
    costs = np.repeat(g.random((13, 1)), 3, axis=1)
    p = Panel(("fixed8", "pass", "main"), counts, obs, costs, np.ones(3))
    total, y, t, ys, ts = sample([p], 1000)
    assert np.array_equal(total, [217, 93, 31])
    np.testing.assert_allclose(ys[:, 0], ys[:, 2])
    np.testing.assert_allclose(ts[:, 0], ts[:, 1])
    np.testing.assert_allclose(y[0], obs[:, 0].sum(0) / total[[0, 0, 1, 2, 0, 0, 0, 0]])
    np.testing.assert_allclose(t, costs.sum(0) + 1.0)
    _, fx, c = conclusion([p], "main", draws=500)
    assert not c["joint"] and c["quality_lower_pass"]
    assert all(v["lo"] == v["hi"] == 1 for v in fx)
    assert all(v["late_lo"] == v["late_hi"] == 0 for v in fx)
