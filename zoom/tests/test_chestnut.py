from itertools import product
from math import sqrt

import numpy as np
import pytest

from src.chestnut import Risk, quadratic


@pytest.mark.parametrize("seed", range(128))
def test_robust_mix(seed):
    rng = np.random.default_rng(seed)
    q = rng.uniform(0.0001, 0.9999)
    a, b = sorted(np.exp(rng.uniform(-4, 4, 2)))
    e = rng.uniform(0, 6) if seed % 3 else 0
    p = Risk(q, a, b, e)
    v = p.finite()
    lo, hi = p.bracket
    assert lo <= v <= hi
    assert abs(p.difference(v)) < 1e-10
    assert abs(p.bisect() - v) < 1e-10
    for level in (0, 1, 3, 7, 10, 20):
        w = p.bisect(level)
        assert abs(v - w) <= (hi - lo) / (2 << level) + 1e-10
        assert p.risk(w) - p.risk(v) <= (hi - lo) / (2 << level) + 1e-10
    n = 2 + seed % 5
    masses = q * rng.dirichlet(np.ones(n))
    for w in (0, v, 0.5, 1.0):
        x = p.risk(w)
        assert p.risk(v) <= x + 1e-10
        assert abs(p.direct(w, *p.witness(w)) - x) < 1e-10
        for factors in product((a, b), repeat=n):
            assert p.direct(w, masses, factors) <= x + 1e-10
    w = p.grid(12)
    assert p.risk(w) + 1e-10 >= p.risk(v) and abs(w - v) <= (hi - lo) / 12 + 1e-10


@pytest.mark.parametrize(
    "a,b,e",
    [
        (0.1, 10.0, 0.0),
        (0.1, 0.3, 1.0),
        (1.0, 1.0, 0.0),
        (0.4, 0.4, 4.0),
        (1e-6, 1e4, 0.0),
        (2.0, 2.01, 2.0),
    ],
)
def test_one_group(a, b, e):
    p = Risk(0, a, b, e)
    assert p.finite() == p.bisect() == p.grid(6) == 0
    assert p.risk(0) == 0
    u = Risk(1, a, b, e)
    assert u.finite() == u.bisect() == u.grid(9) == 1
    assert abs(u.risk(1) - e - (sqrt(b) - sqrt(a)) / (sqrt(b) + sqrt(a))) < 1e-10


def test_high_value_uncertainty_live_only_event():
    x = Risk(0.5, 0.8, 1.2, 3.0)
    w = 1.0
    assert x.options(w)[2][0] > max(x.options(w)[:2])[0]
    assert x.risk(w) == pytest.approx(1 + 2 * x.bracket[1])
    assert x.finite() == pytest.approx(x.bracket[1])


@pytest.mark.parametrize("u", (0.001, 0.12, 0.5, 0.75, 0.99999))
def test_known_offset(u):
    r = Risk(u, 1.25, 1.25, 0.25)
    w = r.share(1.25)
    assert r.bisect() == r.finite() == w
    assert r.risk(1.0) == pytest.approx(1 - w + 0.25 * w)
    assert r.risk(w) == pytest.approx(0.25 * w)


@pytest.mark.parametrize(
    "args",
    [
        (-1, 1, 1, 0),
        (2, 1, 2, 0),
        (0.5, 0, 1, 0.5),
        (0.1, 2, 1, 1),
        (0.1, 0.5, 1, -1),
        (0.1, 1, 1, np.nan),
    ],
)
def test_bad(args):
    with pytest.raises(ValueError):
        Risk(*args)


def test_quadratics():
    assert sorted(quadratic(1, -5, 6)) == [2, 3]
    assert quadratic(0, 1, -3) == [3]
    assert quadratic(0, 0, 5) == []
    assert quadratic(1, 0, 0) == [0]
    assert quadratic(1, 0, 1) == []


@pytest.mark.parametrize("seed", range(64))
def test_corner(seed):
    from src.chestnut import Sites, sums

    rng = np.random.default_rng(seed)
    n = 1 + seed % 8
    counts = rng.integers(1, 81, n).tolist()
    menu = Sites(sums(counts))
    total = sum(counts)
    assert menu.menu == tuple(
        sorted(
            {
                sum(c for c, b in zip(counts, v, strict=True) if b) / total
                for v in product((False, True), repeat=n)
            }
        )
    )
    assert menu.gap <= max(counts) / total + 1e-14
    r = Risk(rng.uniform(0.0001, 0.9999), 0.1, 2 + seed / 100, (0, 1, 3)[seed % 3])
    for w in (0, r.finite(), 1):
        m = [x * r.u / total for x in counts]
        worst = max(r.direct(w, m, f) for f in product((r.a, r.b), repeat=n))
        assert abs(menu.risk(r, w) - worst) < 1e-12
        assert -1e-12 <= r.risk(w) - worst <= menu.bound(r) + 1e-12


@pytest.mark.parametrize("counts", [(), (-1, 2), (1, 0), (False, 1), (3.1, 0.9)])
def test_bad_sums(counts):
    from src.chestnut import sums

    with pytest.raises(ValueError):
        sums(counts)


def test_one_key():
    from src.chestnut import Sites, sums

    p = Sites(sums([1024]))
    for e in (0, 0.04, 2):
        r = Risk(0.6, 0.5, 2, e)
        s0, s1 = r.bracket
        for w in (0, 0.5, 1):
            assert p.risk(r, w) == pytest.approx(max(abs(s - w) + e * s for s in (s0, s1)))
