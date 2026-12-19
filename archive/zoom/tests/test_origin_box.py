from itertools import product

import numpy as np
import pytest

from src.origin_box import VIEWS, expose, read
from src.origin_law import Recipe, evaluate


def unit(score, cost, views):
    used = set()
    out = []
    for total, renew, count in views:
        if renew:
            used = set()
        price = np.ones_like(cost) if count else cost
        room = total - sum(price[i] for i in used)
        for j in np.argsort(-score, kind="stable"):
            if j not in used and price[j] <= room:
                room -= price[j]
                used.add(j)
        out.append(np.isin(np.arange(len(score)), list(used)))
    return np.array(out)


@pytest.mark.parametrize("seed", range(100))
def test_necessity_by_enumeration(seed):
    rng = np.random.default_rng(seed)
    n = 6
    lo = rng.integers(-2, 4, size=n).astype(float)
    hi = lo + rng.integers(0, 4, size=n)
    mid = lo + (hi - lo) * rng.uniform(size=n)
    c = rng.integers(1, 11, size=n)
    views = ((2, 1, 1), (4, 0, 1), (8, 1, 0), (11, 0, 0), (16, 0, 0), (13, 1, 0))
    show, take, violations = expose(lo[None], hi[None], mid[None], c[None], views)
    check = unit(mid, c, views)
    np.testing.assert_array_equal(show[0], check)
    assert not (take[0] & (hi == lo)).any()
    # Full simultaneous guarantee, including all earlier locked memberships.
    uncertain = False
    for use in product((False, True), repeat=n):
        if not np.array_equal(unit(np.where(use, hi, lo), c, views), check):
            uncertain = True
            break
    assert uncertain == bool(take[0].any()) == bool(violations[0].any())


@pytest.mark.parametrize("seed,model,k", list(product(range(9), ("link", "given"), (1, 5, 16))))
def test_adaptive_against_exhaustive(seed, model, k):
    rng = np.random.default_rng(seed)
    n, m = 4, 47
    c = rng.integers(8, 450, (n, m))
    x = {name: rng.normal(-3, 2, (n, m)) for name in ("hazard", "prior", "later")}
    z = x[model] = rng.normal(-2, 5, (n, k, m))
    s = Recipe("hazard", model, k, 1.5, (0.0, 1.0, 2.0)[seed % 3], 0.1 + 0.1 * seed)
    full = evaluate(x, s)
    for group in ("sets", "all", "words"):
        goal = np.stack([unit(a, b, VIEWS[group]) for a, b in zip(full, c, strict=True)])
        for kind in ("full", "all", "sparse", "rows", "two"):
            got = np.zeros_like(z, int)

            def observe(q, i, j, got=got, kind=kind):
                if kind != "all":
                    assert (i < j).all()
                np.add.at(got, (q, i, j), 1)
                return z[q, i, j]

            r = read(x, c, s, observe, group, kind)
            np.testing.assert_array_equal(r.show, goal)
            assert got.max() <= 1
            np.testing.assert_array_equal(got.sum((1, 2)), r.paid)
            np.testing.assert_array_equal(got.any(2).sum(1), r.started)
            if kind in ("all", "full"):
                np.testing.assert_allclose(r.guess, full, atol=2e-12)


def test_none_required():
    rng = np.random.default_rng(42)
    n, m = 16, 64
    cost = rng.integers(10, 250, (n, m))
    x = {"prior": np.tile(-np.arange(m) * 0.05, (n, 1)), "later": np.zeros((n, m))}
    s = Recipe("prior", "link", 8, 1.0, 2.0, 0.0)

    def broken(q, i, j):
        raise AssertionError("Unnecessary edge")

    a = read(x, cost, s, broken)
    assert not a.paid.any()


def test_bounds():
    c = np.ones((2, 12), int)
    v = VIEWS["sets"]
    for a, b, x in ((c * 3, c * 2, c * 1), (c, c * 2, c * 3)):
        with pytest.raises(ValueError):
            expose(a, b, x, c, v)
    with pytest.raises(ValueError):
        expose(c, c, c, c, [(20, 0, 1)])
    with pytest.raises(ValueError):
        expose(c, c, c, c, [(20, 1, 1), (24, 0, 0)])
    with pytest.raises(ValueError):
        expose(c, c, c, c * 0, v)
