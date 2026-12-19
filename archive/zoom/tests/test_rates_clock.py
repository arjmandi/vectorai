from itertools import product

import numpy as np
import pytest

from experiments.rates_scale import SHAPES, one, sample
from src.native import extension
from src.rates_clock import FLOOR, METHODS, RESTRICTED, Solver, prices


def test_order():
    menu = prices()
    assert len(menu) == len(set(menu)) == 257
    assert min(menu) == FLOOR and max(menu) == 6.0
    np.testing.assert_array_equal(sorted(menu), np.linspace(-2, 6, 257))


@pytest.mark.parametrize("size", range(1, 6))
def test_exact_gates(size):
    fields = np.array(list(product((-1, 0, 1), repeat=2 * size)), dtype="f").reshape(-1, 2)
    ptr = np.arange(0, len(fields) + 1, size, dtype="i")
    codes = extension("rates").field(fields, ptr)[0].reshape(len(ptr) - 1, -1)
    summary = extension("rates_gate").prepare(fields, ptr, True)
    sorted_ = np.sort(codes, axis=1)
    np.testing.assert_array_equal(summary[:, 0], sorted_[:, -1])
    if size > 1:
        np.testing.assert_array_equal(summary[:, 1], sorted_[:, -3])
    else:
        assert np.isneginf(summary[:, 1]).all()
    ref = Solver("direct", fields, ptr)
    for name in METHODS:
        model = Solver(name, fields, ptr)
        assert model.nbytes > 0
        for p in (0, -2, -1, -0.5, 0.5, 1, 1.5, 2):
            a, b = ref.read(p)
            u, v = model.read(p)
            np.testing.assert_array_equal(a, u)
            np.testing.assert_array_equal(b, v)
        if name in RESTRICTED:
            with pytest.raises(ValueError):
                model.read(-2.01)


@pytest.mark.parametrize("seed", range(24))
def test_shortened_indices(seed):
    rng = np.random.default_rng(seed)
    length = rng.integers(0, 51, 30, dtype="i")
    ptr = np.r_[0, np.cumsum(length)].astype("i")
    fields = rng.integers(-12, 13, (ptr[-1], 2), dtype="i").astype("f") / 4
    ref = Solver("direct", fields, ptr)
    truth = {p: ref.read(p) for p in prices()[:33]}
    for name in METHODS:
        model = Solver(name, fields, ptr)
        for p, (a, b) in truth.items():
            u, v = model.read(p)
            np.testing.assert_array_equal(a, u)
            np.testing.assert_array_equal(b, v)


def test_close_price():
    v = extension("rates_gate")
    x = np.array([[1e30, 1], [-1e30, 2]], "f")
    p = np.array([0, 2], "i")
    f = v.prepare(x, p, True)
    a, b, n = v.read(x, p, f, 0.0)
    assert n == 0 and a.tolist() == [0, 2] and b.tolist() == [0, 3]
    assert f[0, 1] < 0
    f[0, 3] = 3
    with pytest.raises(ValueError):
        v.read(x, p, f, 0.0)


@pytest.mark.parametrize("kind", SHAPES)
def test_scale(kind):
    x, _ = sample(10, kind)
    assert x.shape == (1024, 2) and x.dtype == np.float32
    r = one(10, kind)
    assert r["visits"] <= 2 * r["returned"] + 1
    if kind == "constant":
        assert r["peak_depth"] == 2048 and r["visits"] == 1
    if kind == "increasing":
        assert r["peak_depth"] == 2
    if kind == "cascade":
        assert r["peak_depth"] == 2047
        assert r["paired_in_scan"] == 1023


def test_rejected():
    with pytest.raises(ValueError):
        Solver("unknown", None, None)
    with pytest.raises(ValueError):
        sample(25, "constant")
