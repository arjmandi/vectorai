import os
from shutil import which

import numpy as np
import pytest

from src.moments import decision
from src.support import direct, distribution
from src.tails import ORDERS, Batch

pytestmark = pytest.mark.skipif(
    not which(os.environ.get("CXX", "c++")), reason="Needs C++ compiler"
)


def law(a, b):
    ids = np.arange(len(a) + len(b))
    return distribution(len(ids), [1.0], [((ids[: len(a)], a), (ids[len(a) :], b))])


@pytest.mark.parametrize("kind", ["dense", "sparse", "skew", "spike"])
def test_tails_and_subsets(kind):
    rng = np.random.default_rng(974)

    def prob(n):
        if kind == "dense":
            return rng.uniform(0.15, 0.95, n)
        if kind == "sparse":
            return rng.uniform(0.004, 0.8, n) / n
        if kind == "spike":
            return rng.choice([0.2, 0.9], size=n)
        return np.clip(rng.beta(0.5, 1.3, size=n), 1.0e-5, 1.0 - 1.0e-5)

    laws = [
        (prob(n), prob(m))
        for n, m in [(1, 1), (3, 2), (4, 9), (10, 9), (9, 14), (30, 17), (68, 11), (82, 123)]
    ]
    b = Batch(laws)
    values = [direct(law(*t)) for t in laws]
    for name in ["field", "counts"]:
        for order in ORDERS[name]:
            setup, reader = b.writer(name, order)
            setup()
            out, kept, intervals = reader.observe()
            for arr, ids, (low, high), v in zip(out, kept, intervals, values, strict=True):
                k = v.shape[1]
                assert np.all(low[: len(ids), :k] <= v[ids] + 1.0e-11)
                assert np.all(high[: len(ids), :k] >= v[ids] - 1.0e-11)
                if arr[9] == 1:
                    path, stop = decision(v)
                    assert arr[8] == stop and np.array_equal(path, arr[:k])
    setup, reader = b.writer("marginal", 1)
    setup()
    assert np.all(reader.query()[:, 9] == 2)


def test_one_pair_storage_and_uncertainty():
    a = np.full(400, 0.005)
    a[0] = 0.975
    a[1] = 0.975 - 1.0e-14
    b = Batch([(a, a[::-1])])
    run, reader = b.writer("field", 2)
    run()
    assert reader.size == 376
    assert reader.query()[0, -1] == -1
    with pytest.raises(ValueError):
        b.writer("field", 3)
    with pytest.raises(ValueError):
        Batch([([1.0], [0.5])])


@pytest.mark.parametrize(
    "name,k", [("field", 2), ("counts", 8), ("cascade", 4), ("count_cascade", 8)]
)
def test_analytic_same_title_order_and_parallel_counts(name, k):
    rng = np.random.default_rng(42)
    a = rng.uniform(0.0001, 0.001, 350)
    b = rng.uniform(0.0001, 0.001, 370)
    a[:4] = [0.975, 0.975 - 1.0e-13, 0.58, 0.25]
    b[:5] = [0.79, 0.65, 0.51, 0.36, 0.15]
    batch = Batch([(a, b)])
    raw, plain = batch.writer(name, k, fast=True)
    opt, merged = batch.writer(name, k, merge=True)
    raw()
    opt()
    np.testing.assert_allclose(plain.code, merged.code, rtol=1.0e-11, atol=1.0e-12)
    assert plain.query()[0, -1] == -1
    val = merged.query()[0]
    assert val[-1] == 1 and tuple(val[:2]) == (0, 1)
    a[1] = a[0]
    raw, reader = Batch([(a, b)]).writer(name, k, merge=True)
    raw()
    assert reader.query()[0, -1] == -1


@pytest.mark.parametrize("seed", range(3))
def test_dense_bounds(seed):
    from src.support import contributions

    rng = np.random.default_rng(seed)
    a, b = rng.uniform(0.31, 0.91, (2, 256))
    batch = Batch([(a, b)])
    expected, stop = decision(contributions(law(a, b)))
    for name, k in [("dense", 1), ("cascade", 4), ("count_cascade", 8)]:
        raw, r = batch.writer(name, k, merge=True)
        raw()
        got = r.query()[0]
        np.testing.assert_array_equal(got[:8], expected)
        assert tuple(got[8:]) == (stop, 1)


@pytest.mark.parametrize("seed", range(8))
def test_distinct_matching_addresses(seed):
    from src.support import contributions

    rng = np.random.default_rng(seed)
    a = rng.uniform(0.002, 0.055, 72)
    b = a.copy()
    # Changing one parameter makes corresponding scores move in opposite directions.
    b[0] = 0.975
    a[0] = 0.975 + 1.0e-7
    batch = Batch([(a, b)])
    ref = contributions(law(a, b))
    assert np.all(ref[0] > ref[len(a)])
    assert np.all(ref[1 : len(a)] < ref[len(a) + 1 :])
    for name, k in [("control", 8), ("two_terms", 2), ("cascade", 4)]:
        raw, r = batch.writer(name, k, align=True)
        raw()
        got = r.query()[0]
        if got[-1] == 1:
            w, stop = decision(ref)
            assert np.array_equal(w, got[:8]) and stop == got[8]
    a[0] = b[0]
    raw, r = Batch([(a, b)]).writer("two_terms", 2, align=True)
    raw()
    assert r.query()[0, -1] == -1


def test_full_reference_is_consistent():
    from experiments.long_eval import reference, reference_table
    from src.support import contributions

    rng = np.random.default_rng(77)
    a = rng.uniform(0.1, 0.8, 150)
    b = rng.uniform(0.1, 0.8, 309)
    v = contributions(law(a, b))
    t, q, _ = reference_table(len(a) + len(b))
    audit = np.zeros((18, 17))
    actual = reference(np.r_[a, b], len(a), t, q, audit)
    z = v[audit[:, 0].astype(int)]
    assert np.all(z >= audit[:, 1:9]) and np.all(z <= audit[:, 9:])
    expected, stop = decision(v)
    np.testing.assert_array_equal(actual, np.r_[expected, stop, 1])


def test_mirrored_dense_difference_survives_high_precision():
    # A product of many (1-p) values makes the difference smaller than binary64
    # rounds can reliably distinguish. Integrate exactly as rational polynomials.
    from fractions import Fraction as F

    p, q = F(9750001, 10000000), F(975, 1000)
    fixed = [F(1, 2)] * 72

    def mult(a, b):
        out = [F(0)] * (len(a) + len(b) - 1)
        for i, x in enumerate(a):
            if x:
                for j, y in enumerate(b):
                    out[i + j] += x * y
        return out

    def poly(leading, omit=False):
        a = [1 - leading, leading]
        for x in fixed[1:] if omit else fixed:
            a = mult(a, [1 - x, x])
        if omit:
            a = [F(0)] + [v * fixed[0] for v in a]
        else:
            a[0] = F(0)
        return a

    def integrate_tagged(first, other):
        c = mult(poly(first, True), poly(other))
        return sum(2 * e / (i + 1) for i, e in enumerate(c))

    a = integrate_tagged(p, q)
    b = integrate_tagged(q, p)
    assert a < b and float(a) == float(b)
