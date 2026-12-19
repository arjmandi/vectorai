"""Independent explicit-grid, bisection and arbitrary perturbation checks."""

import numpy as np
import pytest

from src.native import extension


@pytest.fixture(scope="module")
def core():
    return extension("book_roots")


def random_example(seed, n):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 9)) * np.array(
        [0.5, 0.1, 0.05, 0.01, 0.002, 0.001, 0.0005, 0.0001, 0.00002]
    )
    x[:, 1] -= 0.76
    return x.astype("f")


def dense(c, r, known=False):
    xx = np.linspace(-1, 1, r)
    if known:
        w = np.array([0.7, 0.1, 0.1, 0.1], dtype="f").astype(float)
        update = np.tanh(c[:, None].astype(float) + 0.45 * xx[None, :, None]) @ w
    else:
        update = xx + c.astype(float) @ np.polynomial.chebyshev.chebvander(xx, 8).T
    x = np.zeros(len(c))
    for _ in range(16):
        x = np.clip(np.array([np.interp(u, xx, y) for u, y in zip(x, update, strict=True)]), -1, 1)
    return x


def test_interpolator_matches_explicit_table(core):
    x = random_example(14, 32)
    b = np.random.default_rng(42).uniform(-2.5, 2.5, (32, 4)).astype("f")
    for d, kind in ((x, False), (b, True)):
        for r in (2, 3, 7, 9, 33, 58, 1025, 65537):
            cut = d[:5] if r > 2000 else d
            assert np.allclose(core.sample(cut, r, kind), dense(cut, r, kind), rtol=0, atol=2e-13)


def test_outward_calculation(core):
    c = random_example(1, 270)
    z, slope, m, s = core.limits(c).T
    p = c.astype(float)
    p[:, 1] += 1.0
    d = np.polynomial.chebyshev.chebder(p.T)
    e = np.polynomial.chebyshev.chebder(d)
    xx = np.linspace(-1, 1, 77)
    assert (np.abs(np.polynomial.chebyshev.chebval(xx, d)) <= slope[:, None] + 1e-14).all()
    assert (np.abs(np.polynomial.chebyshev.chebval(xx, e)) <= m[:, None] + 1e-14).all()
    assert (sum(slope**j for j in range(16)) <= s + 1e-13).all()
    for r in (2, 3, 4, 6, 9, 14, 75, 511, 8293, 65537):
        pred = core.sample(c, r, False)
        assert np.all(abs(pred - z) <= s * (m / (2 * (r - 1) ** 2) + 2e-10))


def test_disjoint_intervals_and_exact_ties(core):
    c = np.zeros((8, 9), "f")
    c[:, 1] = -1
    c[:, 0] = [0.5, 0.4, 0.3, -1.0, 0.1, 0.1, 0.1, 0.1]
    lo, hi, cost = core.sweep(c, 4, 1e-10, 32)
    assert np.array_equal(lo, [[2, 2, 2, 0], [0, 0, 0, 0]])
    assert np.array_equal(hi, [[1, 1, 1, 0], [1, 1, 1, 1]])
    assert cost[0, 0] == 0 and cost[1, 5] == 4


def test_dominance_with_nonmonotone_curves(core):
    n, m = 12, 23
    x = random_example(32, n * m)
    x[:, 0] *= 0.02
    for noise in (1e-10, 1e-5):
        lo, hi, stats = core.sweep(x, m, noise, 128)
        assert lo.shape == (n, m) and np.all(lo.astype(bool) <= hi)
        selected = np.zeros_like(hi)
        grid_heads = set()
        for r in (*range(2, 152), 201, 580, 3581, 5048, 65537, *map(int, np.unique(lo[lo > 0]))):
            score = core.sample(x, r, False).reshape(n, m)
            ids = (-score).argsort(axis=1, kind="stable")[:, :3]
            mask = np.zeros_like(hi)
            mask[np.arange(n)[:, None], ids] = 1
            assert np.all(mask <= hi) and np.all(mask[lo == r])
            selected |= mask
            grid_heads.add(mask.tobytes())
        assert len(grid_heads) > 2
        assert np.all(selected[lo > 0])
        assert np.all(stats[:, 5] == np.sum(hi.astype(bool) & (lo == 0), axis=1))


def test_real_perturbations_fit_upper(core):
    x = random_example(372, 19)
    x[:, 0] *= 0.01
    noise = 1e-5
    rng = np.random.default_rng(124)
    lo, hi, _ = core.sweep(x, len(x), noise, 16)
    for r in (2, 3, 5, 7, 9, 19, 63, 101):
        nodes = np.linspace(-1, 1, r)
        u = nodes + x.astype("d") @ np.polynomial.chebyshev.chebvander(nodes, 8).T
        z = np.zeros(len(x))
        for _ in range(16):
            p = np.array([np.interp(t, nodes, values) for t, values in zip(z, u, strict=True)])
            z = np.clip(p + rng.uniform(-noise, noise, size=z.shape), -1, 1)
        ids = np.argsort(-z)[:3]
        assert hi[0, ids].all() and set(np.flatnonzero(lo[0] == r)) <= set(ids)


def test_limits_reject_bad_inputs(core):
    x = random_example(17, 21)
    with pytest.raises(ValueError):
        core.sweep(x, 3, 1e-10, 19)
    with pytest.raises(ValueError):
        core.sweep(x, 4, 1e-10, 32)
    with pytest.raises(ValueError):
        core.sweep(x, 3, -1e-10, 32)
    with pytest.raises(ValueError):
        core.sample(x, 65538, False)
    with pytest.raises(ValueError):
        core.sample(x, 1, False)
    x[0, 0] = np.nan
    with pytest.raises(ValueError):
        core.sample(x, 3, False)
