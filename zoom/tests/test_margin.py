from itertools import product

import numpy as np
import pytest
from scipy.optimize import minimize

from src.margin import SIMPLE, TREES, coverage, decide, direct, mixture, plan
from src.windows import Windows


@pytest.mark.parametrize("cap", [1, 4, 9, 30, 50])
@pytest.mark.parametrize("noise", [0.001, 1, 7, 1000])
def test_field_equals_enumeration_on_all_cuts(cap, noise):
    rng = np.random.default_rng(cap)
    ns = [1, 3, 11, 21, 32, 49]
    p = np.r_[0, np.cumsum(ns)]
    x = rng.normal(size=(p[-1], 3)) * noise
    rows = []
    ref = []
    for i, n in enumerate(ns):
        for a, b in product(range(n), range(1, n + 1)):
            if b - a >= min(n, cap):
                rows.append([i, a, b])
                ref.append(direct(x[p[i] : p[i + 1]], a, b, cap, temp=2.2, scales=(1, 3, 16, 128)))
    c = coverage(x, p, rows, cap, temp=2.2, scales=(1, 3, 16, 128))
    assert np.max(abs(c - ref)) < 3e-10
    assert (c >= 0).all() and (c <= 1).all()


def test_exponential_is_correct_when_one_endpoint_pinned():
    z = np.full((139, 2), -2200.0)
    z[80, 0] = z[85, 1] = 0.0
    cuts = [[0, 0, 139], [0, 0, 86], [0, 80, 139], [0, 80, 110], [0, 1, 78]]
    c = coverage(z, [0, len(z)], cuts, scales=(4,))
    a, b = 1 - np.exp(-1 / 4), 1 - np.exp(-25 / 4)
    assert np.allclose(c, [[1, 1, 1], [1, 0, a], [1, 0, a], [1, 0, a * b], [0, 0, 0]])


def test_one_answer_short_and_adversarial_alignment():
    x = np.full((212, 2), -2100.0)
    x[1, 1] = x[-2, 0] = 330.0
    c = coverage(x, [0, len(x)], [[0, 4, 108], [0, 111, 211], [0, 0, 212]], cap=18)
    ref = [direct(x, a, b, cap=18) for a, b in ((4, 108), (111, 211), (0, 212))]
    assert np.allclose(c, ref)


def test_linear_mixture_boundaries():
    r = np.random.default_rng(42)
    for count in range(1, 5):
        for k in range(14):
            x = r.random((25, count))
            if k % 4 == 0:
                x[:, ::2] = 0
            if count > 1 and k % 4 == 1:
                x[:, 1] = x[:, 0]
            y = r.random(25) if k % 3 else np.ones(25) * (1 - k % 2)
            w = mixture(x, y)
            assert w.shape == (count,) and w.min() >= 0 and w.sum() <= 1 + 1e-10

            def objective(v, x=x, y=y):
                return np.square(x @ v - y).mean()

            oracle = minimize(
                objective,
                np.zeros(count),
                method="SLSQP",
                bounds=[(0.0, 1.0)] * count,
                constraints=[{"type": "ineq", "fun": lambda v: 1.0 - v.sum()}],
                options={"ftol": 1e-12},
            )
            assert oracle.success
            assert np.isclose(objective(w), oracle.fun, rtol=0, atol=1.0e-9)


def test_prices_and_widths():
    n = 48
    rng = np.random.default_rng(198)
    lengths = rng.integers(61, 385, (n, 8))
    y = dict(lengths=lengths, question=rng.integers(1, 36, n))
    idx = np.arange(lengths.size)
    p = np.r_[0, np.cumsum(lengths.ravel())]
    x = rng.normal(0, 4, (p[-1], 3))
    x[: p[6]] = 0
    f = plan(y, x, p)
    for d in idx:
        model = Windows.posterior(x[p[d] : p[d + 1]], temp=1.7)
        for k, w in enumerate((64, 96, 128)):
            origin = model.best(w, 10, 1.0)
            assert np.array_equal(f.spans[d, k], [origin.start, origin.end])
        assert f.spans[d, -1, 0] == 0
        assert f.spans[d, -1, 1] == min(model.n, 381 - y["question"][d // 8])
    for key in SIMPLE:
        m = f.inputs(key)
        assert np.min(m) >= 0 and np.max(m) <= 1 and (m[f.same] == 0).all()
        w = np.full(m.shape[-1], 1 / m.shape[-1])
        h = m @ w
        assert (decide(h, 0.0, f.paid) == 3).all()
        choose = np.stack([decide(h, p, f.paid) for p in (0.0, 0.0004, 0.005, 0.01, 0.025)])
        assert np.all(np.diff(choose, axis=0) <= 0)
    extra = rng.normal(size=(n * 8, 13))
    sel = rng.choice(len(idx), 120, replace=False)
    pp = np.r_[0, np.cumsum(lengths.ravel()[sel])]
    xx = np.concatenate([x[p[d] : p[d + 1]] for d in sel])
    limited = plan(y, xx, pp, sel)
    for view in TREES:
        assert np.array_equal(limited.inputs(view, extra), f.inputs(view, extra)[sel])
    assert np.array_equal(decide(np.zeros((1, 3)), 0.1, np.array([[3, 3, 3, 4]])), [2])


def test_boundary_validation():
    logs = np.zeros((99, 2))
    for p, q in [
        ([0, 8, 7, 99], [[0, 0, 8]]),
        ([0, 99], [[0, 0, 21]]),
        ([0, 100], [[0, 0, 50]]),
        ([0, 99], [[0, -1, 50]]),
        ([0, 99], [[0, 0, 100]]),
        ([0, 99], [[0.0, 0.0, 99.0]]),
        ([0, 9, 99], [[1, 0, 90], [0, 0, 9]]),
        ([0, 99], [[1, 0, 33]]),
    ]:
        with pytest.raises(ValueError):
            coverage(logs, p, q)
    with pytest.raises(ValueError):
        coverage(logs, [0, 99], [[0, 0, 33]], temp=0)
    with pytest.raises(ValueError):
        coverage(logs, [0, 99], [[0, 0, 33]], scales=(0,))
    with pytest.raises(ValueError):
        decide(np.ones((1, 3)), -1.0, np.ones((1, 4)))
    with pytest.raises(ValueError):
        mixture(np.ones((1, 5)), np.ones(1))
    with pytest.raises(ValueError):
        mixture(np.ones((1, 3)), np.zeros(2))
    logs[0, 0] = np.inf
    with pytest.raises(ValueError):
        coverage(logs, [0, 99], [[0, 0, 33]])
