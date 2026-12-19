from dataclasses import replace

import numpy as np
import pytest

from src.beacon import outcomes
from src.beacon_field import (
    ARMS,
    BITS,
    POWERS,
    PREFIX,
    SIZE,
    Benefit,
    buy_count,
    estimate,
    gap,
    normalized,
    predictors,
    prefix_buy,
)
from src.beacon_model import Model, fit
from src.beacon_panel import build, result_table, summary
from tests.test_beacon import example


def sample(seed=0, n=40):
    y, z = example(seed, n)
    r = np.random.default_rng(seed + 40)
    scores = r.random((n, 8, 2))
    source = r.integers(10, size=n)[:, None] == np.arange(8)
    return y, z, scores, source, np.arange(n) // 2


def model(y, seed=1):
    r = np.random.default_rng(seed)
    n = len(y["question"])
    return estimate(y, [r.random((n, 8)), r.random((n, 8))], r.random(n), np.zeros((n, 5, 4)))


@pytest.mark.parametrize("seed", range(50))
def test_exact(seed):
    y, z, *_ = sample(seed, 21)
    f = model(y, seed)
    x = f.field("winner", seed % 5, seed % 2)
    result = x.weights @ BITS.T
    result[:, 0] = x.fallback
    np.testing.assert_allclose(x.prefix(), result[:, PREFIX])
    price = seed / 67
    every = result - price * SIZE[None, :]
    j = x.buy(price)
    assert np.allclose(x.value(j, price), every.max(1))
    row = np.arange(len(z))
    for mode in ("greedy", "direct"):
        q = x.buy(price, mode)
        assert np.all(every[row, q] <= every.max(axis=1) + 1e-12)
    for menu in ARMS:
        sel = prefix_buy(x.prefix(), menu, price)
        labels = PREFIX[list(menu)]
        assert np.isin(sel, labels).all()
        assert np.allclose(every[row, sel], np.max(every[:, labels], axis=1))


@pytest.mark.parametrize("seed", range(12))
def test_derivative(seed):
    y, z, *_ = sample(seed)
    f = model(y, seed).field("winner", 2, 4)
    point = np.random.default_rng(seed).random((len(z), 8))
    point[0, 0] = 1
    point[1, :2] = 1
    slope = f.gradient(point)
    for j in range(8):
        a, b = point.copy(), point.copy()
        a[:, j] = 0
        b[:, j] = 1
        np.testing.assert_allclose(slope[:, j], f.solution(b) - f.solution(a), atol=2e-14)
    dense = point[:, None, :]
    expectation = np.where(BITS[None, :, :], dense, 1 - dense).prod(axis=2)
    payoff = f.weights @ BITS.T
    payoff[:, 0] = f.fallback
    np.testing.assert_allclose(f.solution(point), (payoff * expectation).sum(axis=1))


def test_greedy_fails():
    x = Benefit(np.array([[0.4, 0.35, 0.25, 0, 0, 0, 0, 0]]), np.array([0.37])).checked()
    assert x.buy(0.1, "greedy")[0] == 0
    assert x.buy(0.1)[0] == 7
    assert x.value(np.array([7]), 0.1)[0] == pytest.approx(0.7)
    assert x.value(np.array([0]), 0.1)[0] == pytest.approx(0.37)
    with pytest.raises(ValueError):
        x.buy(-0.1)
    with pytest.raises(ValueError):
        x.solution(2 * np.ones((1, 8)))


@pytest.mark.parametrize("seed", range(16))
def test_masks(seed):
    values = sample(seed)
    x = build(*values)
    y, z, s, src, t = values
    p = model(y, seed)
    row = np.arange(len(t))
    grades = outcomes(*values)
    for label in ("learned", "retrieval", "locator"):
        for j in range(9):
            chosen = buy_count(y, p, label, j)
            assert np.all(SIZE[chosen] == j)
            baseline = x.choose(chosen)
            assert np.allclose(baseline["f1"], s[row, x.addresses[row, chosen], int(j > 0)])
        if label != "learned":
            m = gap(y, p, label)
            assert np.all((SIZE[m] >= 1) & (SIZE[m] < 8))
    assert np.isin(gap(y, p, "retrieval", True), PREFIX).all()
    masks = np.tile(PREFIX, (len(row), 1)).T
    table = result_table(x, masks)
    for j, m in enumerate(masks):
        actual = summary(x.choose(m, True, grades), x.flags)
        for k, r in table.items():
            if k != "worst":
                assert np.isclose(r[j], actual[k])
    with pytest.raises(ValueError):
        x.choose(np.full(x.n, 256))
    with pytest.raises(ValueError):
        x.choose(np.full(x.n, 2), True, grades)
    assert np.all(x.contains[:, POWERS].sum(axis=1) == 1)
    assert np.allclose(p.direct(1, 1), 0)
    with pytest.raises(ValueError):
        replace(p, winner=-p.winner).check()


def test_training(tmp_path):
    values = sample(2, 450)
    y, z, s, src, c = values
    # Randomly make some cheap responses and full responses identical at the nominated index.
    p = model(y)
    i = np.arange(100)
    z[i, p.pointer[i], 2] = 500
    z[i, p.pointer[i], 1] = y["ends"][i, p.pointer[i]]
    log = fit(*values, folder=tmp_path, rounds=3)
    assert len(log) == 4
    reader = Model(tmp_path)
    out = reader(y)
    assert out.winner.shape == (450, 8)
    with pytest.raises(ValueError):
        reader(dict(y, article=c))
    with pytest.raises(ValueError):
        predictors(dict(y, scores=s))
    (tmp_path / "winner.cbm").write_bytes(b"0000")
    with pytest.raises(ValueError):
        Model(tmp_path)
    with pytest.raises(ValueError):
        normalized(np.zeros((1, 8)))
