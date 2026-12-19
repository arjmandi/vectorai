from fractions import Fraction as Q
from itertools import product
from math import comb
from random import Random

import pytest

from src.strips_exact import Site, integrate


def brute(sites, discount, subset):
    options = []
    for i, site in enumerate(sites):
        law = site.outcomes if subset & (1 << i) else ((site.skip, Q(1)),)
        choices = [(x, p * site.keep) for x, p in law] + [(0, 1 - site.keep)]
        options.append([(x, p) for x, p in choices if p])
    y = Q(0)
    for terms in product(*options):
        weight = Q(1)
        for _, p in terms:
            weight *= p
        ordered = sorted((x for x, _ in terms), reverse=True)
        y += weight * sum(v * d for v, d in zip(ordered, discount, strict=False))
    return y


def constant(keep, w):
    return Site(keep, w, [(w, 1)])


def test_complements():
    q, r = Q(1, 2), Q(1, 3)
    a = Site(q, Q(3, 10), [(0, Q(1, 2)), (Q(3, 5), Q(1, 2))])
    b = Site(r, Q(7, 10), [(Q(2, 5), Q(1, 2)), (1, Q(1, 2))])
    out = integrate([a, b])
    assert out.prices == (q * r / 40, q * r / 40)
    assert out.polynomial[1:] == (0, q * r / 20)


@pytest.mark.parametrize("seed", range(28))
def test_direct_subsets(seed):
    rng = Random(seed + 1007)
    n = 1 + seed % 5
    k = rng.randrange(1, n + 1)
    sites = []
    for _ in range(n):
        low, high = sorted(rng.choices(range(6), k=2))
        keep = Q(rng.randrange(6), 5)
        p = Q(rng.randrange(5), 4)
        law = [(low, p), (high, 1 - p)]
        x = p * low + (1 - p) * high if seed % 3 else Q(rng.randrange(6))
        sites.append(Site(keep, x, law))
    d = tuple(Q(1, i + 1) for i in range(k))
    values = [brute(sites, d, j) for j in range(1 << n)]
    out = integrate(sites, d)
    assert out.opening == values[0]
    assert out.final == values[-1]
    for i, v in enumerate(out.prices):
        cost = sum(
            (values[m | (1 << i)] - x) / (n * comb(n - 1, m.bit_count()))
            for m, x in enumerate(values)
            if not m & (1 << i)
        )
        assert v == cost
        if seed % 3:
            assert v >= 0
    z = Q(3, 7)
    exact = sum(
        x * z ** m.bit_count() * (1 - z) ** (n - m.bit_count()) for m, x in enumerate(values)
    )
    assert out.at(z) == exact
    front = integrate(sites, d, hi=z)
    back = integrate(sites, d, lo=z)
    assert front.final == back.opening == exact
    assert front.integral + back.integral == out.integral
    assert all(a + b == c for a, b, c in zip(front.prices, back.prices, out.prices, strict=True))


@pytest.mark.parametrize("m", [1, 2, 7, 10, 16])
def test_constant_sites(m):
    sites = [constant(Q(j, m), j % 3) for j in range(m)]
    result = integrate(sites, tuple(Q(1, m) ** j for j in range(m)))
    assert result.prices == (0,) * m
    assert result.final == result.integral == result.opening


def test_bad():
    with pytest.raises(TypeError):
        Site(0.125, 1, [(1, 1)])
    with pytest.raises(ValueError):
        Site(1, 1, [(1, Q(1, 3))])
    with pytest.raises(ValueError):
        integrate([constant(0, 1), constant(1, 1)], (1, 2))
    with pytest.raises(ValueError):
        integrate([], ())
