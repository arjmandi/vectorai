from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.pear import (
    ALPHAS,
    CONTROLS,
    FAMILIES,
    MENUS,
    PRICES,
    SIGNALS,
    Rule,
    candidates,
    features,
    grid,
    legal,
    select,
    tail_mass,
)
from src.pear_budget import assess, choose, mixture, rank
from src.pear_read import Store, cached
from src.pine import visible
from src.yew import METHODS


@pytest.mark.parametrize("m", [1, 2, 7, 28, 29, 30, 31, 59, 60, 61, 379, 381])
@pytest.mark.parametrize("width", [1, 2, 3, 7, 29, 30, 31, 384])
def test_rolling(m, width):
    rng = np.random.default_rng(m * width)
    y = rng.exponential(size=(6, m))
    y[0] = 0
    y[1, ::3] = 1e-100
    a = tail_mass(y, width)
    b = np.stack([y[:, i : i + width].sum(1) for i in range(m)], axis=1)
    np.testing.assert_allclose(a, b, rtol=1e-14, atol=0)


def test_tiny_survival():
    y = np.zeros((1, 61))
    y[0, [0, 30, 60]] = [1.0, 1.0e-50, 1.0e-100]
    out = tail_mass(y)
    assert np.all(out[0, 1:31] == 1.0e-50) and np.all(out[0, 31:] == 1.0e-100)
    for i in [0, 1, 29, 30, 59, 60]:
        x = np.zeros_like(y)
        x[0, i] = 1
        assert legal(x, y)[0] == out[0, i]
    with pytest.raises(ValueError):
        tail_mass(-y)


@pytest.mark.parametrize("seed", range(6))
def test_prespecified_choices(seed):
    rng = np.random.default_rng(seed)
    q = rng.integers(1, 20, 12)
    d = np.array([1, 2, 4, 7, 15, 29, 30, 31, 64, 127, 201, 356])
    t = visible(d)
    x = rng.random((*t.shape, 5)) * t[:, :, None]
    x = x / x.sum(1, keepdims=True)
    masks = {}
    values = features(x, q, d, lambda k, u, v: masks.update({k: (u, v)}))
    assert np.allclose(values.work[:, 0], 1)
    for k, (_m, f) in enumerate(METHODS):
        first, last = masks[k]
        np.testing.assert_allclose(values.work[:, k], (q + 3 + np.ceil(f * d)) / (q + 3 + d))
        assert not (last & ~first).any()
        for i in range(len(q)):
            a, b, g, late, p = x[i, : d[i]].T
            v = last[i, : d[i]]
            e = first[i, : d[i]]
            j = np.arange(d[i])
            joint = np.outer(a, b)
            gap = j[None, :] - j[:, None]
            joint[(gap < 0) | (gap >= 30)] = 0
            z = (joint * np.outer(v, v)).sum() / joint.sum()
            assert values.exact[i, k] == pytest.approx(z)
            assert values.raw[i, k] == pytest.approx(a[v].sum() * b[v].sum())
            assert values.impact[i, k] == pytest.approx(1.25 - g[e].sum() - 0.25 * late[v].sum())
            assert values.attention[i, k] == pytest.approx(1.25 - p[e].sum() - 0.25 * p[v].sum())
    for menu in MENUS:
        for alpha in ALPHAS:
            for signal in SIGNALS:
                y = values.utility(signal, alpha)
                choices = np.stack([select(y, values.work, menu, p) for p in PRICES])
                cost = values.work[np.arange(len(q)), choices]
                assert np.all(np.diff(cost, axis=0) <= 1e-14)
                assert set(choices.flat) <= set(candidates(menu))
                assert np.all(choices[0] != 1)


def test_zero_legal_mass():
    x = np.zeros((1, 12, 5))
    x[0, -1, 0] = 1
    x[0, 0, 1:] = 1
    z = features(x, np.array([3]), np.array([12]))
    assert np.array_equal(z.exact[0, :2], [1, 1]) and not z.exact[:, 2:].any()
    assert Rule("legal", "all", 0.0, 0.01).choose(z)[0] == 0


def test_ties():
    x = np.ones((4, 11))
    w = np.ones_like(x)
    w[:, 2:] = 0.5
    assert np.array_equal(select(x, w, "all", 0), [2] * 4)
    assert np.array_equal(select(x, w, "uniform", 0.1), [9] * 4)
    assert np.array_equal(select(x, x, "all", 1), [0] * 4)
    with pytest.raises(ValueError):
        select(x, x, "all", -1)


def test_unique_and_freeze():
    rules = grid()
    assert len({r.tag for r in rules}) == 795
    assert len(CONTROLS) == 4 and tuple(len(candidates(m)) for m in MENUS) == (10, 4, 3, 3, 3)
    records = [
        dict(stage="tune", index=i, policy=r.tag, n=2048, token_layers=100, f1=0.5, shortfall=0.01)
        for i, r in enumerate(rules)
    ]
    ix = choose(records)
    for i, k in zip(ix, FAMILIES, strict=True):
        assert i == next(h for h, r in enumerate(rules) if r.kind == k)
        records[i + 2]["shortfall"] = 0
        records[i + 1]["shortfall"] = 0
        records[i + 2]["token_layers"] = 99
        records[i + 1]["f1"] = 0.55
    assert choose(records) == tuple(i + 2 for i in ix)
    records[0]["stage"] = "check"
    with pytest.raises(ValueError):
        choose(records)


def test_fixed_floors():
    z = assess([[1, 1, 0.98, 1], [0.99, 0.99, 0.99, 0.99]], [1] * 4)
    np.testing.assert_allclose(z, [0.01, 0])
    assert rank(z[1], 200, 1.0, 2) < rank(z[0], 100, 1.0, 0)
    assert rank(0, 200, 0.91, 4) < rank(0, 200, 0.90, 1)


def test_mixture():
    y = np.array([[0.4, 0.8], [0.8, 0.4], [0.9, 0.9]])
    c = np.array([0.5, 0.5, 2])
    t = np.array([0.7, 0.7])
    result = mixture(y, c, t)
    assert result.feasible
    assert result.lower == pytest.approx(1.0)
    np.testing.assert_allclose(result.weight, [1 / 3] * 3)
    failed = mixture(y[:2], c[:2], t)
    assert not failed.feasible and failed.lower == pytest.approx(0.1)
    with pytest.raises(ValueError):
        replace(failed, lower=0.09).audit(y[:2], c[:2], t)
    with pytest.raises(ValueError):
        replace(result, multiplier=np.zeros(2)).audit(y, c, t)


@pytest.mark.parametrize("seed", range(45))
def test_linear_dual(seed):
    rng = np.random.default_rng(seed)
    y = rng.uniform(size=(11, 4))
    c = rng.uniform(0.1, 2, size=11)
    t = rng.uniform(0.5, 0.9, size=4)
    sol = mixture(y, c, t)
    assert abs(sol.upper - sol.lower) < 1e-8
    if sol.feasible:
        assert (sol.mean >= t - 1e-9).all()
        assert np.min(c - y @ sol.multiplier) + t @ sol.multiplier == pytest.approx(
            sol.upper, abs=1e-8
        )
    else:
        assert sol.lower > 0
        assert (sol.mean >= t - sol.upper - 1e-9).all()
    mix = mixture(np.vstack((y, t + 0.01)), np.r_[c, 3], t)
    assert mix.feasible
    if sol.feasible:
        assert mix.upper <= sol.upper + 1e-9


def test_only_ordered_purchases_charged():
    paid = np.arange(11 * 4 * 8 * 2).reshape(11, 4, 8, 2) + 1
    raw = np.full((11, 4, 8, 7), np.nan)
    layout = np.zeros((4, 8), int)
    layout[0, 2] = 3
    layout[1, 5] = 10
    i, j = np.array([0, 0, 1]), np.array([2, 0, 5])
    raw[layout[i, j], i, j] = [0, 5, 0, 0, 0.1, 1, 20]
    store = Store(raw, paid)
    v, c = store.buyer(layout)
    v.buy(i, j)
    count = store.audit(layout, v, c)
    assert count[3] == count[10] == count[0] == 1 and count.sum() == 3
    np.testing.assert_array_equal(c[0], paid[3, 0, 2] + paid[0, 0, 0])
    np.testing.assert_array_equal(c[1], paid[10, 1, 5])
    assert not c[2:].any()
    with pytest.raises(ValueError):
        store.audit(layout, v, c + 1)
    with pytest.raises(ValueError):
        v.buy(i, j)


def test_cache_no_answers_or_address_changes():
    ids = np.arange(16).reshape(2, 8)
    seen = []

    def read(model, addr, block, full):
        seen.append((model, full, block))
        return addr, addr, {"pairs": len(addr)}

    call = cached(SimpleNamespace(read=read), ids, dict(exchange=1, equilibrium=2))
    i, j = np.array([0, 1]), np.array([1, 3])
    a, _ = call(i, j, True)
    a[:] = -2
    b, _ = call(i, j, True)
    assert np.array_equal(b[:, 1], [1, 11])
    call(i, j, False)
    assert seen == [(1, True, 64), (2, False, 64)]
    with pytest.raises(ValueError):
        call(i, j + 1, True)
