from itertools import product

import numpy as np
import pytest

from src.withhold import Signal, allocate, profile


def best(p, c, limit, goal):
    masks = np.array(list(product([0, 1], repeat=len(p))), bool)
    fit = masks @ c <= limit
    if goal == "mass":
        value = masks @ p
    else:
        value = np.prod(np.where(masks, 1.0, 1.0 - p), axis=1)
    return value[fit].max()


@pytest.mark.parametrize("seed", range(125))
def test_proof(seed):
    rng = np.random.default_rng(seed)
    n = 2
    m = 1 + seed % 5
    k = m + 3
    cap = 1 + seed % 19
    x = rng.random((n, k))
    c = rng.integers(1, 15, (n, k))
    levels = rng.dirichlet(np.ones(4), size=(2, n, m))
    net = Signal(*levels)
    prob, q = net.expected(x)
    np.testing.assert_allclose((q * prob).sum(2), x[:, :m])
    for goal in ("mass", "complete"):
        value = net.value(x, c, cap, goal)
        control = net.value(x, c, cap, goal, "repeat")
        np.testing.assert_allclose(value, control, rtol=0, atol=1e-12)
        for i in range(n):
            start = best(x[i], c[i], cap, goal)
            for j in range(m):
                w = 0.0
                for s in range(4):
                    post = x[i].copy()
                    post[j] = q[i, j, s]
                    w += prob[i, j, s] * best(post, c[i], cap, goal)
                assert abs(value[i, j] - (w - start)) < 1e-11
        flat = np.ones_like(c)
        exact = net.value(x, flat, 2, goal)
        for a, b in [
            (net.value(x, flat, 2, goal, "fractional"), exact),
            (net.value(x, c, cap, goal, "slots", 2), exact),
        ]:
            np.testing.assert_allclose(a, b, rtol=0, atol=1.0e-12)


@pytest.mark.parametrize("seed", range(80))
def test_control(seed):
    rng = np.random.default_rng(seed)
    base = rng.random((32, 512))
    c = rng.integers(1, 300, (32, 32))
    gain = rng.random(c.shape)
    avoid = rng.random(c.shape) > 0.5
    cap = int(c.sum() // 5)
    read = allocate(gain, c, cap, avoid)
    assert c[read].sum() <= cap
    assert (c[~read & ~avoid] > cap - c[read].sum()).all()
    assert not (read & avoid).any()
    law = Signal(*rng.dirichlet(np.ones(8), size=(2, 32, 32)))
    obs = rng.integers(0, 8, (32, 32))
    control = law.revise(base, obs, read)
    obs[~read] = -1
    np.testing.assert_array_equal(law.revise(base, obs, read), control)
    with pytest.raises(ValueError):
        law.revise(base, obs, ~read)


def test_checks():
    a = np.full((2, 6), 0.5)
    with pytest.raises(ValueError):
        profile(a, a, 12, 2, "mass")
    with pytest.raises(ValueError):
        profile(a, np.ones_like(a, dtype=int), 12, 2, "other")
    with pytest.raises(ValueError):
        Signal(a, a)
    with pytest.raises(ValueError):
        allocate(a, a, 5)
    z = np.full((3, 4, 2), 0.5)
    z[-1, -1, 0] = 0.4
    with pytest.raises(ValueError):
        Signal(z, z)
