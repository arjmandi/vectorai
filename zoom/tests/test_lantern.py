from itertools import product

import numpy as np
import pytest

from src.beacon import locate
from src.lantern import (
    CELL,
    EXACT,
    Channel,
    categories,
    deliver,
    neighborhood,
    reconcile,
    standalone,
)
from src.lantern_fit import Response, fit
from tests.test_beacon_field import sample


def channel(seed, n=6, m=8):
    r = np.random.default_rng(seed)
    p = r.dirichlet(np.ones(m), n)
    return r, Channel(
        p, r.dirichlet(np.ones(15), (n, m)), r.dirichlet(np.ones(15), (n, m))
    ).checked()


@pytest.mark.parametrize("seed", range(19))
def test_laws(seed):
    r, c = channel(seed)
    v = c.prior * r.uniform(1, 9, c.prior.shape)
    previous = -1
    for h in (1, 2, 5, 15):
        d = c.reduce(h)
        q = d.mixture()
        assert np.allclose(q, neighborhood(c.mixture(), h))
        area = d.risk(v)
        assert np.all(area + 1e-12 >= previous)
        previous = area
        for i, j in [(0, 1), (3, 6), (4, 2)]:
            weights = np.delete(v[i], j)
            future = weights[:, None] * d.no[i, j] / q[i, j]
            assert np.allclose(future @ q[i, j], weights)
            assert np.isclose(
                area[i, j], 0.5 * (np.square(future - weights[:, None]) @ q[i, j]).sum()
            )
            # Integrate the piecewise-linear gain curve exactly at all knots.
            grid = np.unique(np.r_[0, weights, future.ravel()])
            new = np.maximum(future[:, :, None] - grid, 0).sum(0)
            old = np.maximum(weights[:, None] - grid, 0).sum(0)
            value = q[i, j] @ new - old
            assert np.min(value) > -1e-12
            assert np.isclose(np.trapezoid(value, grid), area[i, j], atol=1e-12)
    all_ = np.stack((c.no, c.yes), axis=2)
    nominee = r.integers(8, size=len(v))
    same = r.random(size=len(v))
    matched = reconcile(all_, nominee, same)
    assert np.allclose(matched[np.arange(len(v)), nominee, 1][:, EXACT].sum(1), same)
    assert np.array_equal(matched[:, :, 0], c.no)


@pytest.mark.parametrize("seed", range(18))
def test_enumerated(seed):
    r, c = channel(seed, 1, 3)
    p = c.prior[0]
    v = p * r.uniform(0.1, 3, 3)
    b = v[0] * 0.1
    for h in (1, 2, 3):
        q = c.reduce(h)
        for t in (0, 0.07, 0.5):
            best, site, act = standalone(p, v, b, q.yes[0], q.no[0], t)
            rewards = []
            for a in range(3):
                remaining = [j for j in range(3) if j != a]
                conditional = np.broadcast_to(q.no[0, a], (3, h)).copy()
                conditional[a] = q.yes[0, a]
                for options in product(range(4), repeat=h):
                    x = np.zeros((3, h))
                    x[remaining] = np.array(
                        [[int(bool(k & (1 << i))) for k in options] for i in range(2)]
                    )
                    x[a] = 1
                    gain = (v[:, None] * x * conditional).sum() - t * (x.sum(0) @ (p @ conditional))
                    rewards.append(gain)
            assert np.isclose(best, max(b, *rewards))
            assert site == 8 or np.all((act & (1 << site)) == 0)


def test_example():
    p = np.ones(3) / 3
    yes = np.array([[0, 1], [1, 0], [1, 0]], float)
    no = np.tile([1, 0], (3, 1)).astype(float)
    best, a, cont = standalone(p, p, 0.0, yes, no, 0.3)
    assert np.isclose(best, 0.3) and a == 0 and cont.tolist() == [6, 0]
    assert np.isclose(standalone(p, p, 0.0, yes, no, 0.3, allowed=[1])[0], 0.1)
    assert standalone(p, p, 0.5, yes, no, 0.3)[1] == 8
    assert standalone(p, p, 0.5, yes, no, 0.3, mandatory=True)[1] == 0


@pytest.mark.parametrize("h", CELL)
def test_callback(h):
    y, z, *_ = sample(h, 24)
    offer = locate(y)
    offer[::2] = 8
    codes = categories(y, z)
    plan = np.zeros((len(z), h), np.uint8)

    def fetch(i, j):
        assert np.all(i % 2 == 1) and np.all(j == offer[i])
        return z[i, j]

    m, s = deliver(y, offer, plan, fetch)
    assert np.all(m[::2] == 0) and np.all(s[::2] == h)
    assert np.all(s[1::2] == CELL[h][codes[np.arange(1, len(z), 2), offer[1::2]]])
    with pytest.raises(ValueError):
        deliver(y, offer, plan, lambda i, j: z)
    with pytest.raises(ValueError):
        deliver(y, offer, plan + 255, fetch)
    assert deliver(y, np.full(len(z), 8), plan, None)[0].max() == 0


def test_fit(tmp_path):
    y, z, _, a, _ = sample(353, 83)
    # Here the paid category is determined by the event indicator. A random
    # source with independent replies would not have to change the forecast.
    y["prior"][:] = 0
    z[:, :, 2] = 20 * a
    z[:, :, 3] = 0
    report = fit(y, z, a, tmp_path, rounds=3)
    assert len(report) == 2
    reader = Response(tmp_path)
    for k in ("winner", "source"):
        p = reader.predict(y, k)
        assert np.array_equal(p, reader.predict(y, k, batch=11))
        assert np.all(reader.predict(y, k, True) > 0)
        assert np.max(np.abs(p[:, :, 0] - p[:, :, 1])) > 0
        with pytest.raises(ValueError):
            reader.predict(dict(y, raw=z), k)
    (tmp_path / "source.cbm").write_bytes(b"bad")
    with pytest.raises(ValueError):
        Response(tmp_path)
