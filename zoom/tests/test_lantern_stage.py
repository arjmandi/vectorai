from dataclasses import replace

import numpy as np
import pytest

from src.beacon_field import Benefit
from src.beacon_panel import build
from src.lantern import ESTIMATES, standalone
from src.lantern_search import Gate, check_selection, execute, grid
from src.lantern_stage import (
    FAMILIES_ALL,
    Setting,
    calculate,
    labels,
    select,
)
from tests.test_beacon_field import model, sample
from tests.test_lantern import channel


def example(seed, n=34):
    y, z, s, a, b = sample(seed, n)
    r = np.random.default_rng(seed + 76)
    tables = {
        (k, t): r.dirichlet(np.ones(15), (n, 8, 2))
        for k in ("winner", "source")
        for t in (False, True)
    }
    return y, z, tables, model(y, seed + 7), build(y, z, s, a, b)


@pytest.mark.parametrize("seed", range(19))
def test_native(seed):
    r, law = channel(345 + seed, n=9)
    field = Benefit(law.prior * r.uniform(1, 10, law.prior.shape), r.random(9))
    prices = [0.0, 0.07, 0.3, 1.0, 2.0, 4.0]
    for mode in (0, 1, 2):
        before = -1e10
        for h in (1, 2, 5, 15):
            c = law.reduce(h)
            values, first, post = calculate(c, field, prices, mode)
            assert np.all(values >= before - 1e-12)
            before = values
            for row, t in enumerate(prices):
                if mode == 0 and h == 1:
                    mask = field.buy(t)
                    np.testing.assert_allclose(values[row], field.value(mask, t))
                for i in [3, 5, 8]:
                    allowed = None if mode == 0 else [c.prior[i].argmax()]
                    val, j, act = standalone(
                        c.prior[i],
                        field.weights[i],
                        field.fallback[i],
                        c.yes[i],
                        c.no[i],
                        t,
                        allowed,
                        mode == 2,
                    )
                    assert np.isclose(val, values[row, i], atol=1e-12)
                    if j == first[row, i]:
                        assert np.array_equal(act, post[row, i])
                    else:
                        # Ties are possible at zero price or when every branch buys the same set.
                        val2, _, _ = standalone(
                            c.prior[i],
                            field.weights[i],
                            field.fallback[i],
                            c.yes[i],
                            c.no[i],
                            t,
                            [first[row, i]] if first[row, i] < 8 else [],
                            mode == 2,
                        )
                        assert np.isclose(val, val2, atol=1e-12)
            if mode == 0:
                assert np.all(values >= field.fallback - 1e-12)
    with pytest.raises(ValueError):
        calculate(c, field, [-1], 0)
    with pytest.raises(ValueError):
        calculate(replace(c, yes=c.yes[:, :-1]), field, [0.2], 0)


@pytest.mark.parametrize("key", FAMILIES_ALL)
def test_invariance(key):
    y, z, tables, est, _ = example(33, 70)
    for step in (0, 18, 42, 59):
        action, cost = execute(y, est, tables, Setting(key, step=step), z)
        keep = np.zeros(z.shape[:2], bool)
        if action.site is not None:
            i = np.flatnonzero(action.site < 8)
            keep[i, action.site[i]] = True
        other = z.copy()
        other[~keep] = np.nan
        x, t = execute(y, est, tables, Setting(key, step=step), other)
        assert np.array_equal(x.mask, action.mask)
        assert t == cost == z[keep, 6].sum()
        assert np.all(action.first + action.more <= 8)
    policy = Setting(key, full=True)
    all_, charge = execute(y, est, tables, policy, z)
    assert np.all(all_.mask == 255) and charge == 0


def test_repeated():
    _, z, _, _, _ = example(2, 70)
    g = Gate(z)
    i = np.arange(5)
    g(i, i)
    with pytest.raises(ValueError):
        g(i, i)
    for x in [np.array([3, 3]), np.array([3, 2]), np.array([71])]:
        with pytest.raises(ValueError):
            Gate(z)(x, np.zeros_like(x))


def test_grid():
    y, z, tables, est, ledger = example(55, 65)
    rows = [
        v
        for key in FAMILIES_ALL
        for v in grid(y, est, tables, ledger, z, key, premiums=(0, 8), prices=(0, 0.125, 2))
    ]
    selected = list(select(rows))
    settings = labels(selected)
    assert len(settings) == 180
    check_selection(y, est, tables, settings, selected, ledger, z)
    with pytest.raises(ValueError):
        labels(selected[:-1])
    with pytest.raises(ValueError):
        Setting("winner_plain", late=8).checked()


@pytest.mark.parametrize("target", ESTIMATES)
def test_decline(target):
    y, z, tables, est, _ = example(44, 40)
    control = Setting(target + "_fine", step=73)
    closed, fee = execute(y, est, tables, control, z * np.nan)
    assert closed.mask.max() == 0 and fee == 0
