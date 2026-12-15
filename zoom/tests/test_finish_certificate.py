from decimal import Decimal, localcontext
from itertools import combinations, product
from math import prod

import numpy as np
import pytest

from src.finish_certificate import Enclosure, candidate_points, root, scaled
from src.finish_field import Catalog, Field, windows
from src.review_value import law


def dec(x):
    return Decimal.from_float(float(x))


def exact(f, x):
    with localcontext() as ctx:
        ctx.prec = 96
        a = [dec(w) * dec(s) for w, s in zip(f.w, x, strict=True)]
        val = sum(dec(w) * dec(s) for w, s in zip(f.linear, x, strict=True))
        for h, b in enumerate(f.root, 1):
            z = sum((prod(q) for q in combinations(a, h)), Decimal(0))
            if z:
                val += dec(b) * z ** (Decimal(1) / h)
        return val


@pytest.mark.parametrize("seed", range(90))
def test_outward_prefixes(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(1, 7))
    prob = np.zeros((1, 5, 5))
    prob[0] = np.tril(g.random((5, 5)))
    prob[0, 0] = 0
    prob /= prob.sum()
    z = g.normal(size=(1, max(4, n))) * 9
    f = Field.from_law(law(z, prob), 0, np.arange(n))
    w = Enclosure(f, 42)
    x = g.random(n)
    upper = w.majorant(np.maximum(g.random(n), 1e-20))
    for arg in (x, np.zeros(n), np.ones(n), g.integers(0, 2, n)):
        lo, hi = w.interval(arg)
        v = exact(f, arg)
        assert v >= Decimal(lo) / w.unit - Decimal("1e-25")
        assert v <= Decimal(hi) / w.unit + Decimal("1e-25")
        assert hi - lo <= 12
        assert v <= sum(
            Decimal(a) * dec(b) / w.unit for a, b in zip(upper, arg, strict=True)
        ) + Decimal("1e-25")


@pytest.mark.parametrize("seed", range(66))
def test_dynamic_program_excludes_incumbent(seed):
    g = np.random.default_rng(seed)
    m = int(g.integers(1, 5))
    groups = [windows(g.integers(1, 10, 2), g.dirichlet(np.ones(2)), whole=0.05) for _ in range(m)]
    f = Field(g.random(m), g.random(m), g.random(4))
    c = Catalog(groups)
    cap = int(g.integers(0, 25))
    result = c.optimize(f, cap, 5)
    bound = Enclosure(f, 80 if seed % 3 == 0 else 34)
    for chosen in (result.selected[-1], np.zeros(m, "i")):
        proof = bound.verify(c.menus, chosen, cap, candidate_points(result))
        value = exact(f, [a.cover[k] for a, k in zip(groups, chosen, strict=True)])
        eps = Decimal("1e-23")
        rival = Decimal(-1)
        for indices in product(*(range(len(a.cover)) for a in groups)):
            if np.array_equal(indices, chosen):
                continue
            if sum(a.fee[k] for a, k in zip(groups, indices, strict=True)) > cap:
                continue
            rival = max(rival, exact(f, [a.cover[k] for a, k in zip(groups, indices, strict=True)]))
        assert rival <= Decimal(proof.rival) / proof.unit + eps
        assert rival - value <= Decimal(proof.error) / proof.unit + eps
        if proof.exact:
            assert rival <= value + eps
        if proof.within():
            assert 200 * (rival - value) <= exact(f, [1] * m) + eps
        assert proof.lower <= proof.upper


@pytest.mark.parametrize("seed", range(120))
def test_arbitrary_precision_boundaries(seed):
    n = int.from_bytes(np.random.default_rng(seed).bytes(1 + seed * 3), "big")
    for h in range(1, 5):
        for v in (n**h, n**h + 1, max(0, n**h - 1), n):
            q = root(v, h)
            assert q**h <= v < (q + 1) ** h


def test_bad_proofs():
    f = Field(np.array([1.0]), np.array([0.6]), np.array([0.0, 0.0, 0.0, 0.0]))
    w = Enclosure(f, 100)
    with pytest.raises(ValueError):
        w.majorant([0])
    with pytest.raises(ValueError):
        scaled([np.nan])
    with pytest.raises(ValueError):
        w.verify([windows([3], [1.0])], [1], 2, [[1.0]])
    p = w.verify([windows([3], [1.0])], [1], 3, [[1.0]])
    assert p.exact and p.within(0, 1)
