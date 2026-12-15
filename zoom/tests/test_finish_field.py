from itertools import combinations, product

import numpy as np
import pytest

from src.finish_field import Catalog, Field, coefficients, windows
from src.review_value import law


def design(g, n):
    x = g.normal(size=(1, max(4, n + 2))) * 2
    p = np.zeros((1, 5, 5))
    p[0] = np.tril(g.random((5, 5)))
    p[0, 0] = 0
    p /= p.sum()
    d = law(x, p)
    ids = g.permutation(x.shape[1])[:n]
    return Field.from_law(d, 0, ids), p[0], d.w[0, 0], d.share[0, ids]


@pytest.mark.parametrize("seed", range(124))
def test_potential_and_supporting_plane(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(1, 11))
    f, p, w, r = design(g, n)
    x = g.uniform(0.02, 0.98, n)
    exact = 0.5 * np.dot(x, r)
    for k in range(1, 5):
        h = sum(np.prod(row) for row in combinations(f.w * x, k))
        base = sum(np.prod(row) for row in combinations(w, k))
        exact += p[k, k] * (h / base) ** (1 / k)
    u, v = f.gradient(x)
    np.testing.assert_allclose(f.value(x), exact, atol=2e-12)
    np.testing.assert_allclose(u, exact, atol=2e-12)
    np.testing.assert_allclose(v @ x, u, atol=1e-12)
    for h in np.eye(n) * 1e-5:
        assert abs(v @ h - (f.value(x + h) - f.value(x - h)) / 2) < 1e-11
    for _ in range(12):
        y = g.integers(0, 2, n)
        assert v @ y + 1e-12 >= f.value(y)


def raw(lengths, mass, bonus, required):
    n = len(mass)
    for i in range(n):
        for j in range(i + 1, n + 1):
            if required[:i].any() or required[j:].any():
                continue
            yield sum(lengths[i:j]), sum(mass[i:j]) * (1 - bonus) + bonus * (i == 0 and j == n)
    if not required.any():
        yield 0, 0.0


@pytest.mark.parametrize("seed", range(92))
def test_check_discrete_optimum_by_enumeration(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(1, 5))
    f, *_ = design(g, n)
    arrays = []
    for _ in range(n):
        size = int(g.integers(1, 4))
        a = g.integers(1, 10, size)
        v = g.random(size)
        req = (g.random(size) < 0.22) if seed % 3 == 0 else np.zeros(size, bool)
        arrays.append((a, v / v.sum(), g.uniform(), req))
    menus = [windows(*params) for params in arrays]
    budget = int(sum(m.fee.min() for m in menus) + g.integers(0, 32))
    cat = Catalog(menus)
    s = cat.optimize(f, budget, 14)
    direct = cat.optimize(f.direct(), budget, 1)
    first, grad = f.gradient(np.ones(n))
    brute = linear = plane = 0.0
    for plan in product(*(list(raw(*rec)) for rec in arrays)):
        fees, x = zip(*plan, strict=True)
        if sum(fees) > budget:
            continue
        brute = max(brute, f.value(x))
        linear = max(linear, np.dot(f.linear, x))
        plane = max(plane, np.dot(grad, x))
    assert abs(direct.stats[0, 1] - linear) < 1e-12
    assert abs(s.stats[0, 2] - plane) < 1e-12
    assert np.all(s.stats[:, 1] <= brute + 1e-12)
    assert np.all(s.stats[:, 2] >= brute - 1e-12)
    assert np.allclose(s.stats[:, 3], first)
    for k, note in enumerate(s.stats):
        assert abs(note[1] - f.value(s.exposure(k))) < 1e-12
        used = 0
        for (cost, _, _, need), take in zip(arrays, s.reading(k), strict=True):
            used += cost[take].sum()
            assert np.all(take[need])
            ids = np.flatnonzero(take)
            assert len(ids) == 0 or ids[-1] - ids[0] + 1 == len(ids)
        assert used == note[4] <= budget
    stop = cat.optimize(f, budget, 14, 0.04)
    assert len(stop.stats) <= 14
    assert np.allclose(stop.stats, s.stats[: len(stop.stats)])
    assert len(stop.stats) == 14 or brute - stop.stats[-1, 1] <= 0.04 * first + 1e-12
    if sum(m.fee.min() for m in menus) > 0:
        with pytest.raises(ValueError):
            cat.optimize(f, 0)


@pytest.mark.parametrize("seed", range(50))
def test_projection_and_locked_screen(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(4, 22))
    f, *_ = design(g, n)
    a = [g.integers(2, 34, int(g.integers(1, 13))) for _ in range(n)]
    v = [g.dirichlet(np.ones(len(q))) for q in a]
    old = Catalog([windows(t, p, budget=128) for t, p in zip(a, v, strict=True)]).optimize(f, 128)
    new = Catalog(
        [windows(t, p, previous=z, budget=256) for t, p, z in zip(a, v, old.reading(), strict=True)]
    ).optimize(f, 256)
    assert all(np.all(w[z]) for z, w in zip(old.reading(), new.reading(), strict=True))
    assert new.stats[-1, 1] >= old.stats[-1, 1] - 1e-12


def test_reject_undefined_tangents():
    f, *_ = design(np.random.default_rng(42), 3)
    with pytest.raises(ValueError):
        f.gradient([0, 1, 1])
    with pytest.raises(ValueError):
        windows([3, 5], [0.2, 0.3])
    with pytest.raises(ValueError):
        windows([3, 5], [0.3, 0.7], previous=[True, False], budget=2)
    assert coefficients([1, 1, 1, 1]).tolist() == [4, 6, 4, 1]
