from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from src.native import extension
from src.rates import compile_field, direct, endpoints


@pytest.fixture(scope="module")
def cpp():
    return extension("rates")


def consistent(a, b):
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


@pytest.mark.parametrize("n", range(1, 6))
def test_exhaustive(cpp, n):
    x = np.asarray(list(product((-1, 0, 1), repeat=2 * n)), dtype="f").reshape(-1, 2)
    rows = len(x) // n
    ptr = np.arange(rows + 1, dtype="i") * n
    rho, mates, keep, peak, fast = cpp.field(x, ptr)
    assert peak <= 2 * n and fast <= rows * n
    np.testing.assert_array_equal(mates.ravel()[mates.ravel()], np.arange(x.size))
    np.testing.assert_array_equal(rho.ravel(), x.ravel() + x.ravel()[mates.ravel()])
    tree = cpp.Tree(rho, ptr)
    cut = -2.0
    reduced = cpp.Reduced(x, ptr, cut)
    small = cpp.trim(rho, ptr, cut)
    seen = np.zeros((rows, n), bool)
    for p in (3, 2, 1.5, 1, 0, -0.5, -1, -1.5, -2, -3):
        expect = cpp.direct(x, ptr, p)
        truth, ids = expect
        consistent(cpp.read(rho, ptr, p), expect)
        if p >= cut:
            consistent(cpp.sparse(*small, cut, p), expect)
            consistent(reduced.read(p), expect)
        out = tree.read(p)
        consistent(out, expect)
        assert out[-1] <= 2 * len(ids) + rows
        assert np.all(np.diff(truth) % 2 == 0)
        on = (rho > p).reshape(rows, -1)
        raw = np.cumsum(on, axis=1)[:, ::2] % 2
        seen |= raw.astype(bool)
        np.testing.assert_array_equal(keep.reshape(rows, -1) > p, seen)


@pytest.mark.parametrize("seed", range(14))
def test_ragged(cpp, seed):
    rng = np.random.default_rng(seed)
    length = rng.integers(0, 51, 59, dtype="i")
    index = np.r_[0, np.cumsum(length)].astype("i")
    x = rng.normal(size=(index[-1], 2)).astype("f")
    if seed % 2:
        x = np.rint(x)
    rho, mate, hold, *_ = cpp.field(x, index)
    tree = cpp.Tree(rho, index)
    limit = -2
    sparse = cpp.trim(rho, index, limit)
    reduced = cpp.Reduced(x, index, limit)
    for left, right in zip(index[:-1], index[1:], strict=True):
        f = compile_field(x[left:right].ravel())
        np.testing.assert_array_equal(mate[left:right].ravel() - 2 * left, np.array(f.partner))
        np.testing.assert_array_equal(
            rho[left:right].ravel(), np.asarray(f.thresholds, dtype=float)
        )
        np.testing.assert_array_equal(
            hold[left:right], [float(v) if v is not None else -np.inf for v in f.protected]
        )
    for p in (-1.25, 0.0, 0.5, 1.0, 2.0, 3.0):
        expect = cpp.direct(x, index, p)
        consistent(cpp.read(rho, index, p), expect)
        consistent(cpp.sparse(*sparse, limit, p), expect)
        consistent(tree.read(p), expect)
        consistent(reduced.read(p), expect)
    with pytest.raises(ValueError):
        reduced.read(-3)
    with pytest.raises(ValueError):
        cpp.sparse(*sparse, limit, -3)


def ceil64(x):
    nearest = float(x)
    return np.nextafter(nearest, np.inf) if nearest < x else nearest


def test_exact_rounding(cpp):
    hi = np.finfo("f").max
    lo = np.finfo("f").smallest_subnormal
    cases = (0, 1, -1, hi, -hi, lo, -lo, 2.0**-100, 2.0**90, 2.0**27 - 8, 3e-7)
    a = np.asarray(list(product(cases, repeat=2)), dtype="f")
    v = np.arange(len(a) + 1, dtype="i")
    levels, _, keep, *_ = cpp.field(a, v)
    for k, (s, e) in enumerate(a):
        want = Fraction(float(s)) + Fraction(float(e))
        assert levels[k, 0] == levels[k, 1] == keep[k] == ceil64(want)
        for t in (
            float(want),
            np.nextafter(float(want), np.inf),
            np.nextafter(float(want), -np.inf),
        ):
            assert (levels[k, 0] > t) == (want > t)


@pytest.mark.parametrize("seed", range(40))
def test_extreme_rows(cpp, seed):
    rng = np.random.default_rng(seed)
    weights = np.ldexp(rng.normal(size=(13, 2)), rng.integers(-149, 125, (13, 2))).astype("f")
    ptr = np.array([0, len(weights)], "i")
    rho, mate, keep, *_ = cpp.field(weights, ptr)
    ref = compile_field(weights.ravel())
    assert np.array_equal(mate.ravel(), ref.partner)
    assert np.array_equal(rho.ravel(), [ceil64(u) for u in ref.thresholds])
    tree = cpp.Tree(rho, ptr)
    visible = set()
    for p in sorted(set(rho.ravel()) | set(np.nextafter(rho.ravel(), -np.inf)), reverse=True):
        _, expected = direct(weights.ravel(), p)
        observed = cpp.read(rho, ptr, p)
        assert observed[1].tolist() == list(endpoints(expected))
        consistent(tree.read(p), observed)
        for a, b in expected:
            visible.update(range(a, b))
        assert np.flatnonzero(keep > p).tolist() == sorted(visible)


@pytest.mark.parametrize("q", [[0, 2, 1, 2], [-1, 0, 2], [0, 1], [0, 4], []])
def test_handles_invalid_index(cpp, q):
    with pytest.raises(ValueError):
        cpp.field(np.zeros((2, 2), "f"), np.array(q, "i"))


def test_reject(cpp):
    x = np.array([[0, 1], [1, 2]], "f")
    ptr = np.array([0, 2], "i")
    with pytest.raises(TypeError):
        cpp.field(x.astype(float), ptr)
    with pytest.raises(ValueError):
        cpp.field(x.ravel(), ptr)
    with pytest.raises(ValueError):
        cpp.read(np.array([[0.0, 2.0], [0.0, 0.0]]), ptr, 1.0)
    with pytest.raises(ValueError):
        cpp.Tree(np.array([[0.0, 2.0], [0.0, 0.0]]), ptr).read(1.0)
    with pytest.raises(ValueError):
        cpp.direct(x, ptr, np.inf)
    with pytest.raises(ValueError):
        cpp.sparse(ptr, np.array([2, 1], "i"), np.ones(2, "d"), 0, 0.0)
    with pytest.raises(ValueError):
        cpp.sparse(ptr, np.array([2, 3], "i"), np.zeros(2, "d"), 0, 0.0)
    x[0, 0] = np.inf
    with pytest.raises(ValueError):
        cpp.field(x, ptr)


@pytest.mark.parametrize("layout", [[0], [0, 0], [0] * 30])
def test_empty(cpp, layout):
    x = np.zeros((0, 2), "f")
    ptr = np.asarray(layout, "i")
    rho, *_ = cpp.field(x, ptr)
    expected = cpp.direct(x, ptr, 0)
    consistent(cpp.Tree(rho, ptr).read(0), expected)
    consistent(cpp.Reduced(x, ptr, -0.5).read(0), expected)
