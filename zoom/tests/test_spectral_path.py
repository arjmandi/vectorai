from itertools import product

import numpy as np
import pytest

from src.spectral_path import Family, Runs, Writer, seeds


def exact(z, r, q, k, steps, t):
    y = q * np.exp(-r[None, :] * (np.arange(steps + 1)[:, None] * (t / steps)))
    a = y @ z.T
    return np.sort(np.argsort(-a, axis=1, kind="stable")[:, :k], axis=1)


@pytest.mark.parametrize("seed", range(131))
def test_tracks_direct_enumeration(seed):
    g = np.random.default_rng(seed)
    n = 2 + seed % 53
    d = 2 + seed % 27
    k = int(g.integers(1, n + 1))
    steps = int(g.choice([1, 3, 7, 32, 63, 97, 128, 255, 512]))
    t = g.choice([0.2, 2.0, 23.0, 256.0])
    z = g.normal(size=(n, d))
    r = np.r_[0.0, g.uniform(0.0, 1.0, d - 1)]
    if seed % 3 == 0:
        z[::4] = z[0]
    if seed % 4 == 0:
        r[1::4] = 0.0
    q = g.normal(size=d)
    q /= np.linalg.norm(q)
    if seed % 11 == 0:
        q[:] = 0.0
    truth = exact(z, r, q, k, steps, t)
    field = Family(z, r)
    routes = [field.full(q, k, steps, 17, t), field.projected(q, k, steps, 19, t, 0.015)[0]]
    for kind, u in product(("line", "cubic"), (0, 1, 2)):
        x, s = field.path(q, k, steps, kind, u, t)
        assert s["certified"] + s["singletons"] == steps + 1
        assert s["products"] >= s["first_dots"] and s["cells"] == (steps + 1) * n
        routes.append(x)
    for result in routes:
        assert result.lengths.sum() == steps + 1
        np.testing.assert_array_equal(result.get(np.arange(steps + 1)), truth)
        for factor in (1, steps, 2, 4, 8):
            if steps % factor:
                continue
            a = result.subset(factor)
            np.testing.assert_array_equal(a.get(np.arange(a.count)), truth[::factor])
            assert len(a.start) == 1 + np.sum(np.any(np.diff(truth[::factor], axis=0) != 0, axis=1))


def test_interior_winner_is_not_a_knot_winner():
    # A middle score is above 0.1 only when 0.1127 < exp(-t/2) < 0.8873.
    z = np.array([[0.1, 0.0, 0.0], [0.0, 1.0, -1.0]])
    q = np.ones(3)
    r = np.array([0.0, 0.5, 1.0])
    family = Family(z, r)
    for mode in ("line", "cubic"):
        run, _ = family.path(q, 1, 2**20, mode, 0, 10.0)
        assert run.sets[:, 0].tolist() == [0, 1, 0]
        a = (1 + np.sqrt(0.6)) / 2
        times = -2 * np.log([a, 1 - a])
        np.testing.assert_array_equal(run.start[1:], np.ceil(times * 2**20 / 10.0).astype(int))


@pytest.mark.parametrize("k", [1, 6, 16, 30])
def test_constant_tied_curves(k):
    z = np.broadcast_to([2.0, -3.0, 1.0], (30, 3))
    f = Family(z, np.array([0.0, 0.4, 1.0]))
    run, m = f.path(np.array([1.0, -0.1, 0.1]), k, 2**20)
    assert run.start.tolist() == [0]
    np.testing.assert_array_equal(run.sets[0], np.arange(k))
    assert m["splits"] == 0


def test_run_writer():
    t = Writer()
    t.add(np.array([[2, 6], [2, 6], [1, 2]], "i"))
    t.add(np.array([[1, 2], [2, 6], [1, 2], [2, 6]], "i"))
    u = t.finish()
    assert u.start.tolist() == [0, 2, 4, 5, 6]
    assert u.lengths.tolist() == [2, 2, 1, 1, 1]
    assert u.subset(3).sets.tolist() == [[2, 6], [1, 2], [2, 6]]
    assert u.size == 60
    with pytest.raises(ValueError):
        u.get([2, 8])
    with pytest.raises(ValueError):
        u.get(np.array([1.5]))
    with pytest.raises(ValueError):
        u.subset(0)
    with pytest.raises(ValueError):
        u.subset(4)
    with pytest.raises(ValueError):
        Runs(np.array([1]), np.array([[2]]), 4)


@pytest.mark.parametrize("seed", range(32))
def test_bernstein_enclosures(seed):
    g = np.random.default_rng(seed + 9304)
    r = g.random(17)
    q = g.normal(size=17)
    z = g.normal(size=(19, 17))
    a = g.uniform(0, 32)
    width = g.uniform(0.015, 17)
    b = a + width
    x = np.linspace(0, 1, 101)
    y = (q * np.exp(-r[None, :] * (a + x[:, None] * width))) @ z.T
    norm = np.linalg.norm(z, axis=1)
    left = q * np.exp(-r * a)
    right = q * np.exp(-r * b)
    secant = (1 - x[:, None]) * y[0] + x[:, None] * y[-1]
    bound = norm * np.linalg.norm(left * (r * width) ** 2) / 8
    assert (np.abs(y - secant) <= bound + 1e-12).all()
    mid1 = y[0] - width / 3 * ((left * r) @ z.T)
    mid2 = y[-1] + width / 3 * ((right * r) @ z.T)
    w = x[:, None]
    cubic = (
        (1 - w) ** 3 * y[0] + 3 * w * (1 - w) ** 2 * mid1 + 3 * w**2 * (1 - w) * mid2 + w**3 * y[-1]
    )
    bound = norm * np.linalg.norm(left * (r * width) ** 4) / 384
    assert (np.abs(y - cubic) <= bound + 1e-12).all()


def test_invalid_inputs():
    z = np.eye(2)
    q = np.array([1.0, 0.0])
    f = Family(z, q)
    for u in (-1, 3):
        with pytest.raises(ValueError):
            f.path(q, u, 4)
    for v in (np.ones(3), np.array([np.nan, 1]), np.array([4.0, 4.0])):
        with pytest.raises(ValueError):
            f.path(v, 1, 64)
    with pytest.raises(ValueError):
        Family(z, np.array([0.0, -1.0]))
    with pytest.raises(ValueError):
        f.path(q, 1, 4, "wrong")
    with pytest.raises(ValueError):
        seeds(100, 13)
    with pytest.raises(ValueError):
        f.projected(q, 1, 10, 0)
    with pytest.raises(ValueError):
        f.kernel.sets(np.array([[1.0, np.nan]]), 1)
