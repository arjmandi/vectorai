import numpy as np
import pytest

from src.chime import NOW, solve
from src.chime_fit import time_from
from src.fusion import RULES, bins, live, mix, path, replay, sums
from src.trail import Access
from tests.test_chime import sample
from tests.test_lantern_stage import example


@pytest.mark.parametrize("seed", range(16))
def test_laws(seed):
    r, p, f = sample(seed + 98, 24)
    q = r.random(p.shape)
    out = {}
    for key in RULES:
        order, a, w, rem, out[key] = path(p, f, q, key)
        assert np.all((out[key] >= 0) & (out[key] <= 1))
        if key != "prior":
            np.testing.assert_allclose(out[key][:, 0], 1 - q[np.arange(len(p)), order[:, 0]])
    assert np.all(out["time"] <= out["upper"] + 1e-11)
    assert np.all(out["lower"] <= out["time"] + 1e-11)
    assert np.all(out["min"] <= out["mean"])
    assert np.all(out["max"] >= out["mean"])
    np.testing.assert_allclose(path(p, f, p, "sum")[-1], rem[:, 1:])
    n = 250
    for j in range(1, 8):
        samples = r.random((n, len(p), j))
        averages = samples.mean(0)
        left = mix(a[:, :j], averages, rem[:, j], "lower")
        right = mix(a[:, :j], averages, rem[:, j], "upper")
        # Independent binary support with the prescribed means (not a Monte Carlo comparison).
        truth = np.prod(1 - averages, axis=1)
        assert np.all(left <= truth + 1e-12)
        assert np.all(right >= truth - 1e-12)


@pytest.mark.parametrize("seed", range(7))
def test_purchases(seed):
    y, raw, prior, est, ledger = example(93 + seed, 30)
    r, p, f = sample(seed + 65, 30)
    q = r.random(p.shape)
    prices = [0, 0.12, 0.5, 1.5, 10]
    for key in RULES:
        advantage, mask = replay(p, f, q, key, prices)
        for j, k in enumerate(prices):
            for opening in (k, None):
                gate = Access(raw)
                a = live(p, f, key, opening, k, gate, lambda i, t, x: q[i, t])
                gate.match(a)
                expected = mask[j] if opening is None else np.where(advantage > opening, mask[j], 0)
                assert np.array_equal(a.mask, expected)
                hidden = q.copy()
                hidden[(a.mask[:, None] & (1 << np.arange(8))) == 0] = np.nan
                alt = live(p, f, key, opening, k, Access(raw), lambda i, t, x, a=hidden: a[i, t])
                assert np.array_equal(a.trace, alt.trace)
                if key == "time":
                    exact = solve(p, f, [k], NOW, opening is None, replay=time_from(q, p))
                    assert np.array_equal(a.trace, exact.trace[0])


@pytest.mark.parametrize("seed", range(12))
def test_prices(seed):
    r = np.random.default_rng(seed)
    x = r.integers(-2, 20, 50)
    prices = np.arange(12)
    zero = r.normal(size=50)
    positive = r.normal(size=(8, 50))
    got = sums(zero, positive, bins(x, prices), len(prices))
    for k, t in enumerate(prices):
        np.testing.assert_allclose(got[:, k], np.where(x > t, positive, zero).sum(1), atol=1e-11)


def test_errors():
    r, p, f = sample(37, 8)
    with pytest.raises(ValueError):
        path(p, f, p, "invalid")
    with pytest.raises(ValueError):
        bins(p[:, 0], [1, 0])
    with pytest.raises(ValueError):
        mix(p[:, :1], p[:, :1], p[:, 1], "sum")
