from itertools import product

import numpy as np
import pytest

from src.oak import quantize
from src.pine import (
    FRACTIONS,
    SELECTORS,
    Layout,
    allocate,
    diffuse,
    gains,
    locations,
    predict,
    visible,
)
from src.pine_data import bounds, supervision
from src.rowan import Input
from src.rowan_data import Source, Stream


def instance(n=(1, 3, 8, 11, 30, 137, 313), seed=71):
    rng = np.random.default_rng(seed)
    n = np.asarray(n)
    v = visible(n)
    x = rng.random((*v.shape, 5)) * v[:, :, None]
    x /= x.sum(1, keepdims=True)
    pack = Input.make([(np.arange(1, i + 5), np.arange(100, 100 + m)) for i, m in enumerate(n)])
    return x, n, pack


@pytest.mark.parametrize("rate", (*FRACTIONS, 1.0))
@pytest.mark.parametrize("mode", SELECTORS)
@pytest.mark.parametrize("seed", (0, 445))
def test_structure(mode, rate, seed):
    x, n, pack = instance(seed=seed)
    cost = predict(x, n, mode, rate)
    m = np.ceil(rate * n).astype(int)
    np.testing.assert_array_equal(cost.sum(1), 2 * m)
    plan = Layout.make(pack, cost)
    bills = plan.bill()
    np.testing.assert_array_equal(bills["token_layers"], 12 * (m + pack.question + 3))
    assert np.all(bills["padded_layers"] >= bills["token_layers"])
    assert np.all(bills["padded_pairs"] >= bills["attention_pairs"])
    assert np.all(plan.first.sum(1) >= plan.final.sum(1))
    u = np.take_along_axis(plan.ids, plan.gather, axis=1)
    np.testing.assert_array_equal(u, np.take_along_axis(pack.ids, plan.late, axis=1))
    if mode == "matched":
        main = predict(x, n, "heat", rate)
        for level in (1, 2):
            assert np.array_equal((main >= level).sum(1), (cost >= level).sum(1))
    if mode == "window":
        for row, L in enumerate(m):
            ix = np.flatnonzero(cost[row])
            assert len(ix) == L and (np.diff(ix) == 1).all()
            z = x[row, : n[row], :2].mean(1)
            assert np.isclose(z[ix].sum(), max(z[j : j + L].sum() for j in range(len(z) - L + 1)))
    if mode in ("heat", "raw", "nested", "attention"):
        assert np.all(cost[np.arange(len(n)), x[:, :, :2].mean(2).argmax(1)] == 2)
    if rate == 1:
        assert np.array_equal(plan.keep, pack.doc)
    s = np.random.default_rng(98).standard_normal((*plan.final.shape, 2))
    ans = pack.choose(plan.scatter(s), plan.keep)
    assert np.all(pack.surviving(plan.keep, ans))
    assert np.all(ans[:, 2] - ans[:, 1] <= 30)


def test_one():
    x, n, pack = instance([1, 1, 1])
    for m in SELECTORS:
        assert (predict(x, n, m, 0.125) == 2).all()


@pytest.mark.parametrize("steps", [0, 1, 2, 4, 8, 128])
def test_mass(steps):
    x, n, _ = instance()
    v = visible(n)
    y = x[:, :, 2].copy()
    y[~v] = 500.0
    out = diffuse(y, v, steps)
    assert np.all(out >= 0) and not out[~v].any()
    assert np.allclose(out.sum(1), 1)
    assert np.allclose(diffuse(v.astype(float), v, steps), v)
    if steps:
        assert np.all(np.abs(np.diff(out[-1])).sum() < np.abs(np.diff(y[-1])).sum())


def test_heat_equation():
    mask = np.array([[True, True, True, False]])
    v = np.array([[0, 1, 0, 9.0]])
    assert np.allclose(diffuse(v, mask, 1), [[0.25, 0.5, 0.25, 0]])
    assert np.allclose(diffuse(v, mask, 2), [[0.3125, 0.375, 0.3125, 0]])


@pytest.mark.parametrize("seed", range(16))
def test_anchor_optimum(seed):
    x, n, _ = instance([5], seed)
    p = x[:, :, :2].mean(2)
    g, late = x[:, :, 2], x[:, :, 3]
    a = quantize(gains(p, g, late)[0])
    h = np.column_stack((np.zeros(len(a), int), a.cumsum(1)))
    for k in range(1, 6):
        result = allocate(p, g, late, visible(n), np.array([k]), False)[0]
        goal = max(
            sum(h[j, t] for j, t in enumerate(s))
            for s in product(range(3), repeat=5)
            if sum(s) == 2 * k and s[p.argmax()] == 2
        )
        assert np.sum(h[np.arange(5), result]) == goal


def test_bad():
    v, n, p = instance()
    for x in (v * 0.0, np.full_like(v, np.nan), v - 10.0, v[:, 1:]):
        with pytest.raises(ValueError):
            predict(x, n, "window", 0.5)
    with pytest.raises(ValueError):
        predict(v, n, "z", 0.5)
    with pytest.raises(ValueError):
        predict(v, n, "window", 0.6)
    with pytest.raises(ValueError):
        locations(p, np.zeros_like(v[:, :, 0], int))


def test_hard():
    x, n, pack = instance([3] * 4)
    indices = np.arange(4)
    ptr = np.arange(5) * 4
    cost = np.tile([2, 0, 2], (4, 1))
    policy = Layout.make(pack, cost)
    val = np.zeros((16, 2))
    labels = np.array([[0, 2], [-1, -1], [1, 1], [-1, -1]])
    raw, mass, allowed, mark = supervision(pack, policy, val, ptr, indices, labels)
    assert np.allclose(mass.sum(1), 0.75) and np.all(raw == 0)
    assert np.all(allowed.sum(1) == 3)
    assert (mark[[1, 3]] == 0).all() and (mark[2] == -1).all()
    assert (policy.late[0, mark[0]] == pack.begin[0] + np.array([0, 2])).all()


def test_source_offsets():
    offsets = np.array([[0, 2], [3, 4], [5, 7], [0, 2], [3, 4], [6, 9]])
    memory = Stream(np.arange(6), np.array([0, 3, 6]), offsets)
    q = np.array([0, 0, 1, 1])
    data = Source("fit", memory, memory, q, np.array([0, 1, 1, 0]), q, q, q, None)
    target = bounds(data, np.array([0, 1]), np.array([[[0, 4]], [[6, 9]]]))
    np.testing.assert_array_equal(target, [[0, 1], [-1, -1], [2, 2], [-1, -1]])
