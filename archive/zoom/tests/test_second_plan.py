from dataclasses import replace

import numpy as np
import pytest

from src.opportunity import Distribution, signal
from src.second_features import features, logistic, posterior
from src.second_offer import Sequence
from src.second_plan import (
    CAPS,
    METHODS,
    STARTS,
    first_width,
    limit,
    passes,
    possible,
    second_order,
)


class Value:
    def predict(self, x, f):
        return np.stack([-f * 0.001, -f * 0.0008, np.zeros_like(f)], -1)


def sample(seed, n):
    r = np.random.default_rng(seed)
    shape = n, 8
    length = r.integers(30, 340, shape)
    left = r.integers(0, length - 8)
    head = r.normal(size=shape + (6,))
    head[:, :, 0] = left
    head[:, :, 1] = left + 4
    a = dict(
        prior=r.normal(size=shape),
        head=head,
        question=r.integers(5, 24, n),
        lengths=length,
        starts=left * 3,
        ends=left * 3 + 9,
        initial=left,
        last=left + 1,
        lead=np.full(n, 2054),
    )
    s = Sequence.from_inputs(a)
    reply = r.random((n, 6))
    reply[:, 0] = a["starts"][s.index, s.lead]
    reply[:, 1] = reply[:, 0] + 9
    reply[:, 2] *= 18.0
    return a, s, reply


@pytest.mark.parametrize("seed", range(47))
def test_visible(seed):
    a, s, r = sample(seed, 33)
    o = s.first(a, s.start(a, 1), r)
    v = r.copy()
    v[:, 2] += 4.0
    v[:, 1] += 10
    q = replace(o, reply=v, code=signal(r[:, :2], v))
    np.testing.assert_array_equal(features(a, s, o, False), features(a, s, q, False))
    assert np.any(features(a, s, o, True) != features(a, s, q, True))
    # Every field beyond the first five is invisible to calibration.
    v[:, 5] = np.nan
    altered = replace(o, reply=np.column_stack([r[:, :5], np.full(len(r), np.nan)]))
    np.testing.assert_array_equal(features(a, s, o, True), features(a, s, altered, True))


@pytest.mark.parametrize("seed", range(32))
def test_limits(seed):
    r = np.random.default_rng(seed)
    n = 54
    a, s, v = sample(seed, n)
    for start in STARTS:
        cap = next(z for z in CAPS if possible(start, z))
        b = np.array_split(r.permutation(n), 5)
        w = first_width(s, a, start, cap, b, Value())
        o = s.first(a, w, v)
        z = r.normal(size=(n, len(s.labels), 4))
        for mode in ("gate", "calibrated"):
            op = dict(method=mode, arm="p7.2", weight=0.25, stress=15)
            picked, _ = limit(s, o, cap, b, z, op)
            for loc in b:
                assert int((o.cost[loc] + s.charges[loc, picked[loc]]).sum()) <= cap * len(loc)


@pytest.mark.parametrize("seed", range(20))
def test_blind(seed):
    a, s, v = sample(seed, 8)
    o = s.first(a, s.start(a, 1), v)
    d = np.full((8, 8, 4, 15), 1 / 15.0)
    p = np.full((8, 8), 1.0 / 9.0)
    law = Distribution.make(p, p, d, d, d, d)
    u = passes(s, a, o, None, "blind", 0.5, law)
    v[:, 2] = -22.0
    q = replace(o, reply=v, code=np.zeros(8, int))
    np.testing.assert_allclose(u, passes(s, a, q, None, "blind", 0.5, law))
    for mode in METHODS[:3]:
        forecast = passes(s, a, q, None, mode, 0.0, law, np.full((8, 2), 0.4))
        assert np.isfinite(forecast).all()
        assert np.all(forecast[:, :, 0] <= forecast[:, :, 1] + 1.0e-12)
    op = dict(cap=96, method="gate", arm="p2.1")
    order = second_order(s, a, o, None, op)
    assert order.tokens.sum() <= 8 * 96


def test_regression():
    z = np.random.default_rng(16).normal(size=(400, 4))
    q = np.exp(-z[:, 0] * 1.3 + 0.3)
    y = 1.0 / (1.0 + q)
    beta = logistic(z, y, penalty=0.0001)
    estimate = posterior(z, np.stack([beta, beta]))
    np.testing.assert_allclose(estimate[:, 0], y, atol=2.0e-6)
    with pytest.raises(ValueError):
        logistic(z, np.zeros(400))
    with pytest.raises(ValueError):
        logistic(z, y - 2)
    with pytest.raises(ValueError):
        posterior(z, beta)


def test_funding():
    a, s, r = sample(812, 9)
    s.prices[:] = 210
    with pytest.raises(ValueError):
        first_width(s, a, 4, 96, [s.index])
    with pytest.raises(ValueError):
        first_width(s, a, 1, 96, [s.index])
