from itertools import product
from random import Random

import pytest

from src.stable import Price, charge, fixed, free, optimal
from src.triangle import exposed


def brute(seqs, price):
    sites = sorted({x[:d] for x in seqs for d in range(price.grid, len(x), price.grid)})
    best = None
    for keep in product((False, True), repeat=len(sites)):
        chosen = {p for p, k in zip(sites, keep, strict=True) if k}
        paths = tuple((*[d for d in range(1, len(x)) if x[:d] in chosen], len(x)) for x in seqs)
        if any(x - y > price.cap for p in paths for x, y in zip(p, (0, *p[:-1]), strict=True)):
            continue
        cost = 0
        old = set()
        for x, path in zip(seqs, paths, strict=True):
            prev = 0
            for cut in path:
                if cut == len(x) or x[:cut] not in old:
                    cost += price.fee + sum(
                        price.token + price.pair * k for k in range(prev + 1, cut + 1)
                    )
                prev = cut
            old = {x[:cut] for cut in path[:-1]}
        best = cost if best is None else min(best, cost)
    return best


@pytest.mark.parametrize("seed", range(240))
def test_exact(seed):
    rng = Random(seed + 178261)
    grid = rng.choice([1, 1, 1, 2, 3])
    price = Price(
        grid * rng.randint(1, 4),
        grid,
        rng.choice([0, 1, 5, 50]),
        rng.randint(0, 2),
        rng.randint(0, 2),
    )
    seqs = []
    while len(seqs) < 5:
        candidate = tuple(rng.randrange(2) for _ in range(rng.randint(1, 6)))
        if len({x[:d] for x in [*seqs, candidate] for d in range(1, len(x))}) <= 10:
            seqs.append(candidate)
    out = optimal(seqs, price)
    assert out.cost == brute(seqs, price)
    assert free(seqs, price).cost <= out.cost <= fixed(seqs, price).cost
    assert out.cost <= charge(seqs, out.paths, price, cold=True).cost


@pytest.mark.parametrize(
    "seqs",
    [
        ["a"],
        ["a", "a", "a"],
        ["ab", "abcd", "abc", "abd", "a"],
        ["aaa", "baa", "aab", "aab"],
        ["aaa", "aab", "baa", "aab"],
        ["aaaaaa", "aaaaaa", "aaa", "aab", "aaaaaa"],
    ],
)
@pytest.mark.parametrize("cap", [1, 2, 3, 4, 5])
def test_examples(seqs, cap):
    price = Price(cap, 1, 5, 1, 2)
    assert optimal(seqs, price).cost == brute(seqs, price)


@pytest.mark.parametrize("seed", range(125))
def test_aligned(seed):
    rng = Random(31183 + seed)
    prompts = ["1" * rng.randrange(3000) + "2" * rng.randrange(500) + "3" for _ in range(5)]
    price = Price(rng.choice([32, 128, 256, 512]), 16, rng.randrange(128))
    z = optimal(prompts, price)
    assert free(prompts, price).cost <= z.cost <= fixed(prompts, price).cost
    for p in z.paths:
        assert all(not exposed(a, b - a) for a, b in zip((0, *p[:-1]), p, strict=True))


def test_reject():
    for args in [(2, 3, 0), (0, 1, 0), (1, 1, -1), (1, 1, 0, -1), (1, 1, 2.1), (1, False, 0)]:
        with pytest.raises(ValueError):
            Price(*args)
    price = Price(4, 2, 6)
    for paths in [[(3,), (2, 3)], [(1, 3)] * 2, [(2,)] * 2, [(), ()], [(1.5, 3)] * 2]:
        with pytest.raises(ValueError):
            charge(["abc", "abd"], paths, price)
    with pytest.raises(ValueError):
        optimal([], price)
    with pytest.raises(ValueError):
        fixed(["ab"], price, 1)
    with pytest.raises(ValueError):
        free([""], price)


def test_partial_cut_is_useful():
    seqs = ["aaaabbbx", "aaaabbby", "aaaabbbc"]
    price = Price(8, 1, 2)
    z = optimal(seqs, price)
    assert z.retained == (0, 7, 7)
    assert z.cost == 18 < fixed(seqs, price).cost


def test_public_summary():
    from experiments.stable_charge import PRICES, WIDTHS, compare

    seqs = [tuple("a" * j + "b") for j in (1037, 1624, 1810, 2048)]
    uniform = {w: fixed(seqs, Price(w, 16, 0)) for w in WIDTHS}
    assert len(PRICES) == 60
    for p in PRICES:
        x = compare(seqs, p, uniform)
        assert x["minimum_tokens"] == 2052 and x["cold_tokens"] == 6523
        assert x["grid_best_cost"] >= x["planned_cost"] >= x["minimum_cost"]
        if p.grid == 16:
            assert not x["unsafe_implicit"]
