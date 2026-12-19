from itertools import combinations, permutations, product
from math import comb

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.stats import poisson

from src.native import extension
from src.partner_basis import (
    Projection,
    birth,
    distributions,
    erase,
    independent,
    probability,
    states,
    subsets,
    weights,
)
from src.partner_menu import Screen, rules


def setup(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(2, 8)
    rate = np.exp(rng.uniform(-6, 6, (n, n)))
    np.fill_diagonal(rate, 0)
    rate /= rate.sum(1, keepdims=True)
    p = rng.random(n).clip(1e-4, 1 - 1e-4)
    return n, p, rate


@pytest.mark.parametrize("seed", range(50))
def test_birth(seed):
    n, p, r = setup(seed)
    levels = birth(p, r)
    for k, mass in levels.items():
        assert len(mass) == comb(n, k)
        target = {}
        for order in permutations(range(n), k):
            u = p[order[0]] / p.sum()
            for j in range(1, k):
                row = r[list(order[:j])].sum(0)
                row[list(order[:j])] = 0
                u *= row[order[j]] / row.sum()
            code = sum(1 << v for v in order)
            target[code] = target.get(code, 0.0) + u
        assert np.allclose(mass, [target[c] for c in states(n, k).code], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("seed", range(12))
def test_uniformized_time(seed):
    n, p, r = setup(seed)
    n = min(n, 5)
    p, r = p[:n], r[:n, :n].copy()
    r /= r.sum(1, keepdims=True)
    levels = birth(p, r)
    size = min(n, 4)
    rate = np.zeros((1 << n, 1 << n))
    for j in range(size):
        for subset in combinations(range(n), j):
            code = sum(1 << v for v in subset)
            jump = r[list(subset)].sum(0) if j else p.copy()
            jump[list(subset)] = 0
            jump /= jump.sum()
            for i, k in enumerate(jump):
                rate[code, code | (1 << i)] += k
            rate[code, code] -= 1
    for time in (0.1, 1.0, 3.0, 10.0):
        exact = expm(rate * time)[0]
        assert np.isclose(exact[0], np.exp(-time))
        for k, mass in levels.items():
            factor = poisson.pmf(k, time) if k < size else poisson.sf(k - 1, time)
            assert np.allclose(exact[states(n, k).code], factor * mass, atol=1e-12)


@pytest.mark.parametrize("seed", range(140))
def test_equal_marginals(seed):
    n, p, r = setup(seed)
    levels = birth(p, r)
    for k, m in levels.items():
        if k == 1:
            continue
        q, error, _ = erase(n, k, m)
        assert error < 1e-7
        first = weights(p, {k: m})
        alt = weights(p, {k: q})
        assert np.allclose(first, alt, rtol=0, atol=1e-7)
        assert np.allclose(first.sum(), k)
        # Entropy difference and projection divergence agree at equal marginals.
        assert np.isclose(np.log(q) @ m, np.log(q) @ q, rtol=0, atol=1e-7)
        assert -np.log(q) @ q >= -np.log(m) @ m - 1e-7


@pytest.mark.parametrize("seed", range(80))
def test_projection(seed):
    n, p, r = setup(seed)
    v = np.array([0.73, 0.19, 0.08])
    law = distributions(p, r, v, v)[0]["flow"]
    use = np.random.default_rng(seed).permutation(n)[: max(1, n - 1)]
    f = Projection(n, use).solve(law).reshape(2, -1)
    for code, (complete, hit) in enumerate(f.T):
        selected = set(use[(code & (1 << np.arange(len(use)))) != 0])
        a, b = 0.0, 0.0
        for k, mass in law.items():
            for ids, u in zip(states(n, k).items, mass, strict=True):
                if set(ids) <= selected:
                    a += u
                if selected.intersection(ids):
                    b += u
        assert np.allclose([a, b], [complete, hit], atol=1e-10)
    for k, mass in law.items():
        mask = np.zeros(n, bool)
        mask[-k:] = True
        assert probability(law, n, mask) == pytest.approx(mass[-1])


@pytest.mark.parametrize("seed", range(30))
def test_subset_sums_and_probability(seed):
    n, p, _ = setup(seed)
    ids = np.arange(n)
    v = independent(p, ids).reshape(2, -1)
    s = subsets(p)
    for k in range(1 << n):
        use = (k & (1 << ids)) != 0
        assert s[k] == pytest.approx(p[use].sum())
        assert v[0, k] == pytest.approx((1 - np.prod(1 - p[use])) * np.prod(1 - p[~use]))
        assert v[1, k] == pytest.approx(1 - np.prod(1 - p[use]))


@pytest.mark.parametrize("seed", range(30))
def test_price_against_all_plans(seed):
    rng = np.random.default_rng(seed)
    c = np.array([1, 2, 3, 7])
    p = rng.random((4, 2))
    s = Screen(p, c, caps=(2, 4, 8))
    count = np.array([[0.3, 0.5, 0.2], [0.7, 0.2, 0.1]])
    x = rng.random((2, 4, 4))
    x[:, np.arange(4), np.arange(4)] = 0
    x /= x.sum(2, keepdims=True)
    s.prepare(x, count, count[0])
    options = rules()
    for name in ("flow_1_100", "independent_100_20", "odds_50_0", "frequency_0_0"):
        law = options[name]
        picked = s.stage(law.law, 0, np.zeros(2, "i"), law.floor, law.bonus)
        values = s.menu[law.law].reshape(2, 2, -1)

        def utility(pair, values=values, law=law):
            return sum(
                int(
                    np.floor(
                        (values[j, 0, t] + law.bonus * 0.01 * values[j, 1, t]) * (1 << 24) + 0.5
                    )
                )
                for j, t in enumerate(pair)
            )

        best = -1
        for a, b in product(range(16), repeat=2):
            if (
                s.fees[0, a] + s.fees[1, b] > s.bill[0]
                or max(s.fees[0, a], s.fees[1, b]) > s.bound[0, 0]
            ):
                continue
            if any(
                values[j, 1, t] + 1e-12 < values[j, 1, s.ref[j]] * law.floor / 100
                for j, t in enumerate((a, b))
            ):
                continue
            best = max(best, utility((a, b)))
        assert utility(picked) == best


def test_reject_bad_inputs():
    ext = extension("partner_field")
    with pytest.raises(ValueError):
        ext.match([0.4, 0.4], 1, 1e-10, 100)
    with pytest.raises(ValueError):
        ext.transform(np.array([[0, 0.5, 0.5], [0.6, 0.6, 0.1]]))
    with pytest.raises(ValueError):
        birth(np.array([0.5, 0.4]), np.eye(2))
    with pytest.raises(ValueError):
        Projection(8, [0, 0, 3])
    with pytest.raises(ValueError):
        subsets(np.ones(21))
