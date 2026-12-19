from dataclasses import replace
from itertools import permutations

import pytest

from src.ceiling import (
    STOP,
    Certificate,
    Costs,
    Event,
    Q,
    Site,
    bayes,
    bellman,
    bits,
    bounds,
    certify,
    excess,
    expectation,
    grid_law,
    imposed,
    masks,
    measures,
    root,
    violation,
)
from src.ceiling_cases import example, random_case


def test_complements():
    sites = example()
    floor = max(t.prior * t.before for t in sites)
    for k, item in enumerate(sites):
        other = sites[1 - k]
        assert expectation([item.law], other.prior * other.before) == floor
    assert bayes(sites, Q(1, 32)) == bellman(sites, Q(1, 32))
    assert bellman(sites, Q(1, 32)).value > floor
    assert bellman(sites, 0).value == Q(3, 4)


def test_lost_fallback_is_real():
    sites = example()[1:]
    case = Costs.initial(sites, Q(1, 12))
    v = measures(case, certify(case))
    assert v["stop"] == bellman(sites, case.price).value == Q(1, 3)
    assert v["charged"] > v["stop"]


@pytest.mark.parametrize("seed", range(56))
def test_proof(seed):
    n = 2 + seed % 3
    sites = random_case(seed, n, 2 + seed % 2, seed % 4 < 2)
    price = Q(2 ** (seed % 8), 256)
    case = Costs.initial(sites, price)
    answer = bayes(sites, price)
    assert answer == bellman(sites, price)
    x = certify(case)
    out = measures(case, x)
    assert out["stop"] <= answer.value <= out["charged"] <= out["independent"] <= out["free"]
    assert imposed(case.laws, x.prices, case.floor) == out["charged"]
    assert imposed(case.laws, [t / 2 for t in x.prices], case.floor) >= out["charged"]
    if out["separate"] == out["stop"]:
        assert STOP in answer.optimal
    other = x.clip(case)
    for mark in {Q(), case.floor, *x.limits, *[y for law in case.laws for _, y in law]}:
        d, _ = violation(case.all, 0, case.prices(), [excess(law, mark) for law in case.laws])
        assert d == sum(excess(law, mark) for law in other)
    costs = case.prices()
    for mask in masks(case.all):
        best = min(
            sum(
                case.fees[i] * (case.z - sum(case.drops[j] for j in path[:k]))
                for k, i in enumerate(path)
            )
            for path in permutations(bits(mask))
        )
        assert costs[mask] == best * price
    tab = grid_law(other, case.floor)
    gap = out["charged"] - out["stop"]
    for k in (1, 2, 7, 16, 63):
        low, high = bounds(k, tab)
        assert low <= gap <= high
        assert high - low <= (out["separate"] - out["stop"]) * Q(n - 1, n * k)


@pytest.mark.parametrize("seed", range(20))
def test_ties_and_atom_limits(seed):
    case = Costs.initial(random_case(seed, 8, 2 + seed % 5), Q(seed % 4, 19))
    x = certify(case)
    assert measures(case, x)["charged"] == imposed(case.laws, x.prices, case.floor)
    assert certify(case) == x


def test_degenerate_cases():
    site = Site(Q(1, 3), 1, (Event(1, 1, 0, 1),))
    for price in (0, Q(1, 3), 1):
        a = Costs.initial((site, site, site), price)
        c = certify(a)
        r = measures(a, c)
        assert r["charged"] == bellman((site,) * 3, price).value
        if price == Q(1, 3):
            assert set(bellman((site,) * 3, price).optimal) == {-1, 0, 1, 2}
    assert bounds(1, ((), ())) == (0, 0)
    assert root([(Q(1, 2), 3), (Q(1, 2), 3)], 1) == 2
    with pytest.raises(ValueError):
        Site(1, 1, (Event(0, 1, 1, 1),))
    with pytest.raises(ValueError):
        Site(1, 1, (Event(1, Q(1, 2), 1, 1),))
    with pytest.raises(ValueError):
        bayes((site,) * 4, 0)
    a = Costs.initial(example(), Q(1, 42))
    c = certify(a)
    with pytest.raises(ValueError):
        replace(c, prices=(0, 0)).verify(a)
    with pytest.raises(ValueError):
        Certificate((0, 0), (2, 2)).verify(a)
    with pytest.raises(ValueError):
        replace(c, limits=(1,)).verify(a)
    with pytest.raises(ValueError):
        replace(a, z=Q(0))


def test_interval_and_densities():
    sites = random_case(42, 4, 2)

    def yes(z):
        return {
            k for k in range(80) if STOP not in bellman(sites, Q(1, 14), (15, z, Q(k, 40))).optimal
        }

    prior = set(range(80))
    for j in (1, 2, 4, 8):
        v = yes(j)
        if v:
            assert v == set(range(min(v), 1 + max(v)))
        assert v <= prior
        prior = v
