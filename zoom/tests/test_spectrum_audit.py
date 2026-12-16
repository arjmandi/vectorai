from fractions import Fraction
from itertools import product
from math import comb

import numpy as np
import pytest
from scipy.stats import binom

from src.spectrum_audit import (
    CUT,
    DEPTH,
    DEPTHS,
    EARLY,
    RULES,
    SCHEMES,
    SEED,
    acquire,
    audit_threshold,
    calibrate,
    depths,
    draw,
    inspect,
    quantile,
    rank,
    safety,
)


@pytest.mark.parametrize("s", [1, 2, 18, 40, 58, 59, 80, 128, 1000])
@pytest.mark.parametrize("e", [0.01, 0.05, 0.1, 0.2])
@pytest.mark.parametrize("delta", [0.01, 0.05, 0.25])
def test_tolerance(s, e, delta):
    k = rank(s, e, delta)
    assert binom.sf(k - 1, s, 1 - e) <= delta + 1e-14
    assert binom.sf(k - 2, s, 1 - e) > delta - 1e-14
    if e == 0.05 and delta == 0.05:
        assert (k > s) == (s < 59)
        assert audit_threshold(np.arange(s)) == (np.inf if k > s else k - 1)


def test_tiny_queues_by_complete_enumeration():
    rng = np.random.default_rng(815)
    for n in range(2, 7):
        a = rng.integers(-2, 3, n)
        p = np.arange(1, n + 1, dtype=float)
        p /= p.sum()
        for s in (2, 3, 4, 5):
            k = rank(s, 0.4, 0.25)
            bad = 0.0
            for ids in product(range(n), repeat=s):
                z = np.sort(a[list(ids)])[k - 1] if k <= s else np.inf
                missing = p[a > z].sum()
                if missing > 0.4 + 1e-10:
                    bad += np.prod(p[list(ids)])
            assert bad <= 0.25 + 1e-12
            assert (
                sum(comb(s, j) * 0.6**j * 0.4 ** (s - j) for j in range(k, s + 1)) <= 0.25 + 1e-10
            )


@pytest.mark.parametrize("seed", range(16))
def test_leave_one_work_out(seed):
    rng = np.random.default_rng(seed)
    n = 21
    lens = rng.integers(1, 11, n)
    g = np.repeat(np.arange(n), lens)
    z = rng.integers(-10, 10, len(g)).astype(float)
    z[::4] = -np.inf
    for scheme, alpha in [("works", 1 / 8), ("strict", 1 / 20)]:
        losses = []
        for i in range(n):
            held = g == i
            t = quantile(z[~held], g[~held], scheme)
            losses.append(np.mean(z[held] > t))
        assert np.mean(losses) <= alpha + 1e-14
    assert np.isinf(quantile(z[g < 8], g[g < 8], "strict"))
    assert quantile(z[g < 8], g[g < 8], "works") <= np.max(z[g < 8])


def test_audit_draw_works_and_weights():
    books = np.array([35, 35, 35, 36, 37, 37])
    a = draw(books, np.random.default_rng(SEED), 10000)
    rate = np.bincount(a, minlength=6) / len(a)
    np.testing.assert_allclose(rate, [0.1, 0.1, 0.1, 0.5, 0.1, 0.1], atol=0.02)
    assert len(set(a)) == 6 and np.array_equal(a[:128], draw(books, np.random.default_rng(SEED)))
    z = np.arange(len(books))
    assert quantile(z, books, "weighted") == 5
    assert quantile(z, books, "pool") == np.inf
    for a in (np.nan, np.inf, -np.inf):
        v = np.full(16, a)
        if np.isnan(a):
            with pytest.raises(ValueError):
                audit_threshold(v)
            for k in SCHEMES:
                with pytest.raises(ValueError):
                    quantile(v, z, k)
        else:
            assert audit_threshold(v) == np.inf


@pytest.mark.parametrize("seed", range(45))
def test_online_and_calibration(seed):
    rng = np.random.default_rng(seed)
    ids = rng.permutation(DEPTH).astype("i")
    x = rng.normal(size=DEPTH)
    y = x + rng.normal(size=DEPTH) * rng.random()
    if seed % 3 == 0:
        y[:10] += 55
    if seed % 7 == 0:
        x = np.round(x)
        y = np.round(y)
    if seed % 11 == 0:
        y = x
    p = np.lexsort((ids, -x))
    ids, x, y = ids[p], x[p], y[p]
    last, a, z = inspect(ids, x, y)
    target = ids[np.lexsort((ids, -y))[:CUT]]
    wrong = []
    for m in DEPTHS:
        seen = ids[:m][np.lexsort((ids[:m], -y[:m]))[:CUT]]
        if not np.array_equal(seen, target):
            wrong.append(m)
    assert wrong == [m for m in EARLY if m < last]
    for j, k in enumerate(RULES):
        assert z[j] == calibrate(ids, x, y, k)
        if k == "half":
            for m, d in zip(EARLY, a[j], strict=True):
                b = np.sort(y[:m])[-CUT]
                shift = np.mean(y[:m] - x[:m])
                survival = np.exp(-np.sum(np.exp((x[m:] + shift - b) / 0.5)))
                np.testing.assert_allclose(
                    np.exp(-np.exp(-d / 0.5)), survival, rtol=1e-11, atol=1e-11
                )

        def request(threshold, k=k):
            m = int(depths(a[RULES.index(k)], threshold))
            charged = []
            blocked = y.copy()
            blocked[m:] = np.nan

            def observe(start, end):
                charged.extend(range(start, end))
                return blocked[start:end]

            got = acquire(k, threshold, x, observe)
            assert charged == list(range(m))
            np.testing.assert_array_equal(got, y[:m])
            return m

        assert request(z[j]) >= last
        if np.isfinite(z[j]):
            assert request(np.nextafter(z[j], -np.inf)) < last
        for threshold in (-np.inf, 0.0, np.inf):
            assert request(threshold) in DEPTHS


def test_reject_bad_inputs():
    x, y = np.zeros(DEPTH), np.ones(DEPTH)
    ids = np.arange(DEPTH)
    for a, b, c in [(ids, np.arange(DEPTH), y), (ids, x[:-1], y), (x, x, y), (ids, x, np.nan * y)]:
        with pytest.raises(ValueError):
            inspect(a, b, c)
    with pytest.raises(ValueError):
        rank(0)
    with pytest.raises(ValueError):
        rank(1, 1)
    with pytest.raises(ValueError):
        rank(5, Fraction(1, 10), 0)
    with pytest.raises(ValueError):
        acquire("unknown", 1, x, lambda a, b: y[a:b])
    with pytest.raises(ValueError):
        acquire("count", 1, x, lambda a, b: y[a : b - 1])
    with pytest.raises(ValueError):
        depths(np.ones(4), 1)
    with pytest.raises(ValueError):
        depths(np.ones(len(EARLY)), np.nan)
    assert safety("gap", x, y[:8]) == 0
