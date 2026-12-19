from itertools import product

import numpy as np
import pytest
from test_census import brute, labels

from src.census import solve as scan
from src.membership import vocabulary
from src.relay import Fixed, Forecast, solve

ROUTES = ("all", "index", "hybrid", "screen")
ALPHABET = ("two", "!", "one two", "one", "the", "ONE!", "two", "two one", "one two one")


def equivalent(a, b):
    assert np.array_equal(a.spans, b.spans)
    assert np.array_equal(a.logz, b.logz)
    assert np.allclose(a.conditional, b.conditional, rtol=0, atol=2e-10)
    assert a.bound == b.bound


@pytest.mark.parametrize("seed", range(140))
def test_exhaustive(seed):
    rng = np.random.default_rng(seed + 763)
    n = 1 + seed % 7
    words = tuple(rng.choice(ALPHABET, n))
    s = rng.normal(size=(n, 2)) * [0.0, 0.01, 1.0, 19.0, 113.0][seed % 5]
    ids = vocabulary(words)
    z, ref = brute(words, s)
    a = solve(s, ids, 0, "all")
    equivalent(a, scan(s, ids, 0, True))
    assert np.allclose(a.logz, z, atol=1e-10, rtol=0)
    names = labels(words, a.spans)
    assert len(names) == len(ref) and set(names) == set(ref)
    assert np.allclose(a.conditional, [ref[k] for k in names], rtol=0, atol=1e-10)


@pytest.mark.parametrize("seed", range(84))
def test_all_forecasts(seed):
    rng = np.random.default_rng(seed + 917)
    n = 1 + seed % 57
    words = tuple(rng.choice(ALPHABET, n))
    x = vocabulary(words)
    s = rng.normal(size=(n, 2)) * [0.03, 1.0, 4.0, 11.0][seed % 4]
    price = [0.0, 0.1, 0.37, 0.98][seed % 4]
    census = scan(s, x, price, dense=True)
    full = scan(s, x, 0, dense=True)
    for mode in ROUTES:
        q = solve(s, x, price, mode)
        equivalent(q, census)
        assert q.cutoff == census.cutoff
        assert q.work["evaluated"] + q.work["avoided"] == q.work["distinct"]
        assert q.work["pieces"] <= 4 * q.work["groups"]
    h = rng.normal(size=4)
    head = Forecast(h, 0.75, 0.9, 0.6)
    w = head(full.logz)
    mix = [*np.eye(4)[: min(4, n + 1)], w]
    for k, vector in enumerate(mix):
        t = solve(s, x, price, ROUTES[(seed + k) % 4], head if k == len(mix) - 1 else vector)
        assert isinstance(t, Fixed)
        assert np.array_equal(t.prior, vector)
        # Unique canonical addresses, even if several names are co-selected.
        for f in (price, (1 + price) / 2, 1.0):
            a = sorted(map(tuple, t.select(vector, f)))
            b = sorted(map(tuple, full.select(vector, f)))
            assert a == b


@pytest.mark.parametrize("stride", [1, 2, 3, 7, 8, 11, 16, 19, 32, 49])
def test_overlap(stride):
    words = tuple("the" if i % 7 == 5 else str(i % stride) for i in range(99))
    rng = np.random.default_rng(411 + stride)
    a = rng.normal(size=(len(words), 2))
    ids = vocabulary(words)
    ref = scan(a, ids, 0, True)
    ar = solve(a, ids, 0, "all")
    equivalent(ar, ref)
    assert ar.work["groups"] == ar.work["possible"]
    assert ar.work["pieces"] <= 4 * ar.work["groups"]
    # When all atoms are identical, every gap is short. No table is allocated.
    assert (ar.work["lookups"] > 0) == (stride > 1)
    if stride == 1:
        assert ar.work["cells"] == 0 and ar.work["direct"] > 0
    assert ar.work["scans"] <= len(words)
    assert ar.work["repeat"] > 0


def test_equal_atomic_keys():
    for words in product(("the", "cc", "cc cc"), repeat=5):
        a = np.zeros((len(words), 2))
        ids = vocabulary(words)
        equivalent(solve(a, ids, 0, "all"), scan(a, ids, 0, True))


def test_long_gap_inside_a_name():
    words = ("cc", "dd", *("the" for _ in range(263)), "cc", "dd")
    s = np.random.default_rng(410).normal(size=(len(words), 2)) * 2
    v = vocabulary(words)
    a = solve(s, v, 0, "all")
    assert a.work["lookups"] > 0
    equivalent(a, scan(s, v, 0, True))


def test_errors():
    y = np.zeros((2, 2))
    v = vocabulary(("a", "b"))
    for w in (
        [0.0, 0.0, 0.0, 1.0],
        [0.1, 0.0, 0.0, 0.0],
        [0, 0],
        [0.0, 0.0, np.nan, 0.0],
        Forecast(trust=1),
    ):
        with pytest.raises(ValueError):
            solve(y, v, forecast=w)
    z = solve(y, v, forecast=[1.0, 0.0, 0.0, 0.0])
    assert len(z.spans) == 0
    assert len(z.select(z.prior, 0.5)) == 0
    with pytest.raises(ValueError):
        z.select(z.mixture(), 0.5)
    with pytest.raises(ValueError):
        z.select(z.prior, 0.001)
    with pytest.raises(ValueError):
        solve(y, v, route="invalid")
    with pytest.raises(ValueError):
        solve(y, (v[0].astype(np.int64), v[1]))
    with pytest.raises(ValueError):
        solve(y, v, 1.1)
    with pytest.raises(ValueError):
        solve(y, vocabulary(("dd",)))
    with pytest.raises(ValueError):
        solve(np.zeros((4000, 2)), vocabulary(["qq"] * 4000), route="all")
