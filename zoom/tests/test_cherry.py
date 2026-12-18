import numpy as np

from src.cherry import COLUMNS, Calibration, terminal
from src.mint_rules import RULES, Panel


def test_price_shape_and_logistic_stationarity():
    rng = np.random.default_rng(59)
    x = rng.random((210, 16))
    x[:, 7] = 1.0
    y = rng.uniform(size=len(x))
    c, _ = Calibration.fit(x, y)
    assert abs(c.apply(x).mean() - y.mean()) < 2e-6
    assert [len(x) for x in COLUMNS] == [87, 80, 71, 64, 39, 31, 10, 0]
    for v in COLUMNS[2:]:
        assert set(v) <= set(COLUMNS[1])


def test_return_omits_compact_text_when_leader_purchased():
    rng = np.random.default_rng(17)
    n = 48
    i = np.arange(n)
    p = rng.random((n, 8)) + 0.01
    p /= p.sum(1, keepdims=True)
    visible = rng.random((n, 8)) < 0.4
    visible[:, 0] = True
    leader = p.argmax(1)
    visible[:12] = True
    decision = visible.argmax(1)
    votes = rng.random((2, n, 8))
    premium = rng.integers(1, 9, size=(4, n, 8)).astype(float)
    reliability = rng.random((n, 8, 6))
    cheap = rng.random(n)
    sim = np.zeros((n, 9, 9))
    np.einsum("qii->qi", sim)[:] = rng.random((n, 9)) < 0.8
    sim[i, leader, 8] = sim[i, 8, leader] = sim[i, leader, leader] * sim[i, 8, 8] * rng.random(n)
    screen = Panel(
        leader,
        visible,
        np.column_stack([visible, np.ones(n, bool)]),
        decision,
        p,
        votes,
        sim,
        reliability,
        cheap,
        premium,
    )
    assert RULES[914] == ("rich_4", (2, 32), "peak", "own", 0.5, 1.0)
    want = screen.decide()[914]
    known = visible[i, leader]
    result = terminal(
        p,
        np.where(visible, votes[0], np.nan),
        premium[-1],
        visible,
        decision,
        np.where(visible, reliability[:, :, 1], np.nan),
        np.diagonal(sim[:, :8, :8], axis1=1, axis2=2),
        np.where(known, np.nan, cheap),
        np.where(known, np.nan, sim[:, 8, 8]),
    )
    np.testing.assert_array_equal(result, want)
    assert (result[known] < 8).all()


def test_zero_depth_and_equal_leader_are_well_defined():
    p = np.full((2, 8), 0.1)
    y = np.zeros_like(p, bool)
    y[0, 0] = True
    observed = np.where(y, p, np.nan)
    v = terminal(
        p,
        observed,
        np.ones_like(p),
        y,
        np.zeros(2, int),
        observed,
        y,
        np.array([np.nan, 0.5]),
        np.array([np.nan, 1.0]),
    )
    assert v.tolist() == [0, 8]
