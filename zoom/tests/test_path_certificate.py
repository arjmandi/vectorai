from itertools import product

import numpy as np
import pytest
from scipy.special import softmax

from src.bundles import envelope
from src.passage_paths import Paths, solve
from src.path_certificate import check, release


@pytest.mark.parametrize("seed", range(100))
def test_continuum_against_all_subsets_and_breakpoints(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 5
    k = 1 + seed % 4
    price = rng.integers(1, 151, size=n) if seed % 3 else np.ones(n)
    p = softmax(rng.normal(size=n))
    q = softmax(rng.normal(size=k))
    r = rng.normal(size=(n, 8)).clip(-2, 2)
    if seed % 13 == 0:
        q.fill(1.0 / k)
        r.fill(0.0)
        p.fill(1.0 / n)
    law = Paths(p, r, q)
    vtx = np.array(list(product([0, 1], repeat=n)))
    costs = vtx @ price
    values = np.array([law.prefix(np.flatnonzero(bits))[-1] for bits in vtx])
    for s in solve(law, price, steps=4):
        a = check(s, price)
        c = np.r_[0, price[s.order].cumsum()]
        u = s.values
        assert np.all(np.diff(a.rates) <= 1e-12)
        assert np.all(np.diff(a.cuts) > 0)
        ref = envelope(c, u)
        np.testing.assert_allclose(
            np.interp(c, c[ref], u[ref]), np.interp(c, c[a.cuts], u[a.cuts]), atol=1e-10
        )
        yields = []
        for t in np.r_[0, 1, s.slope, a.rates, rng.random(8) / price.mean()]:
            meta = a.choose(t)
            assert np.array_equal(meta, s.order[: len(meta)])
            lower = law.prefix(meta)[-1] - price[meta].sum() * t
            upper = np.maximum(s.credit - price * t, 0).sum()
            gold = (values - costs * t).max()
            assert lower == pytest.approx((u - c * t).max(), abs=2e-11)
            assert lower <= gold + 2e-11 and gold <= upper + 2e-11
            assert gold - lower <= a.maximum + 2e-11
            yields.append(upper - lower)
        assert max(yields) == pytest.approx(a.maximum, abs=2e-11)
        assert a.maximum <= s.worst + 1e-11
        found = np.maximum(s.credit - price * a.witness, 0).sum() - (u - c * a.witness).max()
        assert a.maximum == pytest.approx(found, abs=2e-11)


def test_tie_block_no_uncertainty():
    n = 4
    p = np.full(n, 1.0 / n)
    q = np.array([0.0, 0.0, 0.0, 1.0])
    r = np.zeros((n, 4))
    cost = np.ones(n)
    a, ok = release(p, r, q, cost, steps=0, tolerance=1e-10)
    assert a.raw == 0.4375 and a.maximum == pytest.approx(0, abs=1e-13)
    assert ok and list(a.cuts) == [0, 4]
    assert len(a.choose(0.25001)) == 0
    assert len(a.choose(0.24999)) == 4


def test_unsolved_stays_unsolved():
    p = softmax([1.0, 2.0, 3.0])
    r = np.array([[3, 2, -3], [-1, -1, 2], [-1, 0, -1.0]])
    q = np.array([0.1, 0.9])
    a, ok = release(p, r, q, np.ones(3), steps=0, tolerance=1e-10)
    assert not ok and a.maximum > 0.01
    b, ok = release(p, r, q, np.ones(3), steps=30, tolerance=1e-9, adaptive=False)
    assert ok and b.maximum < 1e-9
    c, ok = release(p, r, q, np.ones(3), steps=30, tolerance=1e-9)
    assert ok and c.step <= b.step
    with pytest.raises(ValueError):
        c.choose(np.inf)
    with pytest.raises(ValueError):
        release(p, r, q, np.ones(3), steps=3, tolerance=-0.2)
