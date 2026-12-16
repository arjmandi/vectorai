from functools import lru_cache

import numpy as np
import pytest
from scipy.integrate import quad

from src.river import (
    BANDS,
    FIXED,
    LEAD,
    PLANS,
    VARIABLE,
    M,
    Plan,
    acquire,
    calibration,
    choose,
    display,
    heat,
    prices,
    quadrature,
    scales,
    selected,
    support,
)


@pytest.mark.parametrize("d", [0.0, -0.75, 0.0001, -8.0, 0.15, 2.0])
@pytest.mark.parametrize("s", [0.0, 1e-4, 0.5, 1.0, 8.0])
def test_heat_flow(d, s):
    density = np.sqrt(2 * np.pi)
    h = heat(d, s)
    assert h == heat(-d, s)
    if s > 0:
        ref = quad(
            lambda z: max(0, d + s * z) * np.exp(-z * z / 2) / density,
            -12,
            12,
            points=[np.clip(-d / s, -12, 12)],
            epsabs=1e-13,
        )[0]
        assert abs(h - (ref - max(0, d))) < 1e-10
    for steps in (1, 3, 10, 100):
        a, b = quadrature(d, s, steps)
        assert a - 1e-14 <= h <= b + 1e-14
        assert b - a <= s / (steps * density) + 1e-14


@pytest.mark.parametrize("seed", range(12))
def test_excluding_one(seed):
    g = np.random.default_rng(seed)
    ids = g.permutation(12)
    m = g.integers(-2, 4, size=12).astype(float)
    sigma = g.uniform(0.5, 1.5, 12)
    sizes = 3, 8
    order, observed = prices(m, ids, sigma, sizes)
    assert np.all(observed["dual"] + 1e-14 >= observed["one"])
    for j, i in enumerate(order):
        ref = 0.0
        for k in sizes:
            other = np.sort(np.delete(m, i))[::-1][k - 1]
            ref += heat(other - m[i], sigma[j]) / k
        assert abs(ref - observed["one"][j]) < 1e-13


def arbitrary_law(m, delta, cost, sizes):
    """Enumerate all stop, inspect and state-dependent continuation choices exactly."""
    n = len(m)

    @lru_cache(None)
    def optimum(past):
        v = m + delta * np.asarray(past)
        options = [display(v, sizes)]
        for j in np.flatnonzero(np.asarray(past) == 0):
            q = [optimum((*past[:j], answer, *past[j + 1 :])) for answer in (-1, 1)]
            options.append(0.5 * sum(q) - cost[j])
        return max(options)

    return optimum((0,) * n)


@pytest.mark.parametrize("seed", range(20))
def test_available_upper_even_after_adaptive_reveals(seed):
    g = np.random.default_rng(seed)
    m = g.standard_normal(6)
    delta = g.uniform(0, 3, len(m))
    fee = g.uniform(0, 0.4, len(m))
    sizes = (1, 2, 4)
    _, _, t = support(m, np.arange(len(m)), sizes)
    # A symmetric two-point observation increases a hinge by half the excess span.
    extras = np.maximum(0, delta - np.abs(m - t[:, None])) / 2
    contributions = (extras / np.asarray(sizes)[:, None]).sum(0)
    upper = np.maximum(0, contributions - fee).sum()
    assert arbitrary_law(m, delta, fee, sizes) - display(m, sizes) <= upper + 1e-10
    assert arbitrary_law(m, delta, contributions, sizes) == pytest.approx(display(m, sizes))


def test_two_zero_gains_do_not_certify_an_early_stop():
    m = np.array([1.0, 0.0])
    delta = np.full(2, 0.75)
    for i in range(2):
        a, b = m.copy(), m.copy()
        a[i] -= delta[i]
        b[i] += delta[i]
        assert a.max() + b.max() == 2 * m.max()
    assert arbitrary_law(m, delta, np.full(2, 1 / 32), (1,)) == 1 + 1 / 8 - 1.5 / 32


@pytest.mark.parametrize("seed", range(5))
def test_purchase(seed):
    g = np.random.default_rng(seed)
    m = g.standard_normal(M)
    if not seed:
        m[:] = 0
    docs = g.permutation(M)
    lengths = g.integers(3, 301, M)
    scales_ = scales(calibration(g.standard_normal((10, M))))
    assert len(BANDS) == 9
    for p in (*FIXED, *VARIABLE):
        keep = acquire(p, m, docs, lengths, scales_)
        assert len(np.unique(keep)) == len(keep)
        if p in FIXED:
            assert len(keep) == p.depth
        if p in LEAD:
            assert np.array_equal(keep, np.lexsort((docs, -m))[: p.depth])
        if p in VARIABLE:
            assert len(keep) <= 128
        if not seed and p in FIXED and p.rule != "kg":
            assert np.array_equal(docs[keep], np.arange(p.depth))


def test_delivery_choice():
    table = {k: dict(hit=1.0, complete=0.5, positions=900, depth=10) for k in PLANS}
    a, b = VARIABLE[:2]
    table[a.name].update(positions=128, complete=0.499)
    table[b.name].update(positions=1, complete=0.493)
    chosen = choose(table)
    assert chosen[0]["name"] == a.name
    assert chosen[1]["name"] not in (a.name, b.name)
    assert selected(chosen)[0] == a
    for args in (("bad",), ("one",), ("lead", 3), ("gap", 0), ("lead", 0, "flat")):
        with pytest.raises(ValueError):
            Plan(*args)
