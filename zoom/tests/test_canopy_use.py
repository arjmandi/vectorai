from dataclasses import replace

import numpy as np
import pytest

from src.beacon import locate
from src.beacon_field import BITS, PREFIX, SIZE
from src.beacon_panel import build
from src.canopy import Law
from src.canopy_fit import Forecast, before
from src.canopy_use import (
    FAMILIES,
    Setting,
    choose,
    evaluate,
    menu,
    resolve,
    restore,
    solve,
    terms,
)
from src.rank_forecast import opening
from tests.test_beacon_field import sample


def example(seed, n):
    r = np.random.default_rng(seed)
    s = r.dirichlet(np.ones(9), size=n)[:, :8]
    p = r.random((n, 3, 8, 8)) * (1 - np.eye(8))
    return Forecast(s, r.random((n, 8)), r.random((n, 8)), r.random((n, 3, 8)), p).checked()


@pytest.mark.parametrize("seed", range(15))
def test_exact_reconstruction(seed):
    """Perfect forecasts for individual cases must reproduce all 256 actual outcomes."""
    y, z, scores, source, articles = sample(seed, 70)
    ledger = build(y, z, scores, source, articles)
    risk = np.repeat(before(y, z)[:, None], 3, axis=1).astype(float)
    forecast = Forecast(
        source.astype(float), scores[:, :, 1], scores[:, :, 0], risk.max(3), risk
    ).checked()
    hard = np.argsort(opening(y), axis=1) >= 3
    table = Law.from_probabilities(risk, forecast.any).table()
    base, late, tail = terms(forecast, table, locate(y), hard, seed % 2 == 0)
    expected = ledger.source * ledger.f1
    np.testing.assert_allclose(base, expected + ledger.source)
    np.testing.assert_allclose(late, expected * ledger.flags[:, 2:3])
    np.testing.assert_allclose(tail, expected * ledger.flags[:, 3:4])


@pytest.mark.parametrize("key", list(FAMILIES))
def test_optimal(key):
    r = np.random.default_rng(99)
    data = r.integers(-2, 100, size=(79, 256)).astype(float)
    data[0] = 1
    fees = [0, 0.021, 1, 3, 7, 45, 600]
    masks = resolve(data, key, fees)
    assert np.all(masks[:, 0] == 0)
    assert np.all(SIZE[masks[1:]] <= SIZE[masks[:-1]])
    if key == "prefix":
        allowed = PREFIX
    elif key == "prefix9":
        allowed = (1 << np.arange(9)) - 1
    elif key == "single":
        allowed = np.flatnonzero(SIZE <= 1)
    else:
        allowed = np.arange(256)
    for fee, picked in zip(fees, masks, strict=True):
        utility = data - fee * SIZE
        assert np.isin(picked, allowed).all()
        np.testing.assert_array_equal(
            utility[np.arange(len(data)), picked], utility[:, allowed].max(1)
        )
        for i in [3, 6, 9]:
            expected = min(allowed, key=lambda a: (-utility[i, a], SIZE[a], a))
            assert picked[i] == expected


@pytest.mark.parametrize("seed", range(5))
def test_choose(seed):
    y, z, grades, a, b = sample(seed + 11, 40)
    ledger = build(y, z, grades, a, b)
    f = example(seed, 40)
    settings = [s for k in FAMILIES for s in menu(k, (0, 0.5, 2), (0, 2))]
    v = solve(y, f, settings, 31)
    w = solve(y, f, settings, 12)
    np.testing.assert_array_equal(v, w)
    rows = list(evaluate(ledger, settings, v))
    selected = list(choose(rows))
    policies = restore(selected)
    assert len(policies) == len(FAMILIES) * 6
    reduced = solve(y, f, [g for t, g in policies], 27)
    for j, (_tag, g) in enumerate(policies):
        assert np.array_equal(reduced[j], v[settings.index(g)])
        assert selected[j]["grounded"] <= selected[j]["f1"]
    with pytest.raises(ValueError):
        restore(selected[1:])
    with pytest.raises(ValueError):
        solve(dict(y, raw=z), f, settings)
    with pytest.raises(ValueError):
        solve(y, replace(f, rival=f.rival + np.eye(8)), settings)
    with pytest.raises(ValueError):
        solve(y, f, [Setting("uniform", 8)])
    with pytest.raises(ValueError):
        solve(y, f, [Setting("single", full=True)])


def test_virtual_read():
    y, *_ = sample(70, 5)
    f = example(771, 5)
    # When all candidates survive, the nonempty no-competition value is additive.
    h = np.argsort(opening(y), axis=1) >= 3
    table = Law.from_probabilities(f.rival, f.any).table("none")
    base, late, tail = terms(f, table, locate(y), h, False)
    weight = f.source * (1 + f.paid + 8 * f.paid * h)
    np.testing.assert_allclose((base + 8 * tail)[:, 1:], (weight @ BITS.T)[:, 1:])
    np.testing.assert_allclose(late[:, 1:], ((f.paid * f.source)[:, 3:] @ BITS[:, 3:].T)[:, 1:])
