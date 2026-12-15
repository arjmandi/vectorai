from itertools import product

import numpy as np
import pytest

from src.offer_groups import EXPECTED
from src.opportunity import Distribution
from src.second_offer import (
    Observation,
    Sequence,
    returns,
    settle,
    simultaneous,
    subsequent,
    summarize,
    update,
)


def inputs(seed, k=4, n=1):
    r = np.random.default_rng(seed)

    def prob(shape):
        z = r.lognormal(0, 1.3, shape)
        return z / z.sum(-1, keepdims=True)

    s = (n, k, 4, 15)
    p = prob((n, k + 1))
    law = Distribution.make(
        p[:, :k], r.random((n, k)), prob(s), prob(s), prob(s), r.random(s)
    ).verify()
    a = dict(
        prior=r.normal(size=(n, k)),
        head=r.normal(size=(n, k, 6)),
        question=r.integers(3, 30, n),
        lengths=r.integers(1, 370, (n, k)),
        starts=np.ones((n, k)),
        ends=np.full((n, k), 3),
    )
    seq = Sequence.from_inputs(a)
    widths = r.integers(1, 5, n)
    raw = r.normal(size=(n, k, 4, 5))
    raw[..., 0] = 1
    raw[..., 1] = 3
    raw[..., 2] *= 10.0
    seen = raw[seq.index, seq.lead, widths - 1]
    obs = seq.first(a, widths, seen)
    return law, seq, a, obs, raw


@pytest.mark.parametrize("seed", range(47))
def test_posterior(seed):
    d, s, _, o, _ = inputs(seed, n=10, k=8)
    future, h, q, m = update(s, o, d)
    assert np.all(q <= h + 1e-14)
    for i, lead in enumerate(s.lead):
        loc = i, lead, o.width[i] - 1, o.code[i]
        p = np.r_[d.prior[i], 1.0 - d.prior[i].sum()]
        lik = np.full(len(p), d.null[loc])
        lik[lead] = d.positive[loc]
        norm = p @ lik
        assert np.isclose(norm, m[i] * d.null[loc])
        posterior = p * lik / norm
        assert np.isclose(posterior[lead], h[i])
        assert np.isclose(posterior[lead] * d.revised[loc] / d.positive[loc], q[i])
        posterior[lead] = 0
        np.testing.assert_allclose(future[i], posterior[:-1])
    v = update(s, o, d, np.stack([h, q / h], 1))
    for z, b in zip(v, (future, h, q, m), strict=True):
        np.testing.assert_allclose(z, b, atol=2e-14)


@pytest.mark.parametrize("seed", range(43))
def test_tower(seed):
    # All choices under the unrevealed first measurement must equal their
    # averages after use of the measurements. Costs in the after policy
    # also count under the true observation distribution.
    d, s, _, o, _ = inputs(seed, k=8, n=3)
    coef = [0, 0.5, 2][seed % 3]
    target = simultaneous(s, o.width, d, coef)
    y = np.zeros_like(target)
    upper = np.zeros(3)
    total = np.zeros(3)
    bid = np.array([1, 0.25, 2, 0.5])
    cost = 0.001 * s.charges
    for v, z in enumerate(EXPECTED):
        r = o.reply.copy()
        r[:, 2:4] = [z, 0.0]
        obs = Observation(o.width, r, np.full(3, v), o.cost)
        _, _, _, norm = update(s, obs, d)
        mass = d.null[s.index, s.lead, o.width - 1, v] * norm
        val = subsequent(s, obs, d, coef)
        y += mass[:, None, None, None] * val
        total += mass
        upper += mass * np.max(summarize(s, val) @ bid - cost, axis=1)
    np.testing.assert_allclose(total, 1.0)
    np.testing.assert_allclose(y, target, rtol=0.0, atol=1.5e-14)
    lower = (summarize(s, target) @ bid - cost).max(axis=1)
    assert np.all(upper >= lower - 1.0e-14)


@pytest.mark.parametrize("seed", range(31))
def test_challengers(seed):
    d, s, _, o, _ = inputs(seed, k=4)
    coefficient = 0.5
    estimates = subsequent(s, o, d, coefficient)
    lead = s.lead[0]
    rank = s.rank(coefficient)[0]
    for option in (0, 1, 7, 9, 13):
        paid = s.plan[0, option]
        at = np.where(paid)[0]
        u = np.zeros((4, 2))
        cond = 0.0
        for event in product(range(15), repeat=len(at)):
            scores = np.full(4, -np.inf)
            loc = {lead: (0, lead, o.width[0] - 1, o.code[0])}
            scores[lead] = rank[lead] + 1.5 * (o.reply[0, 2] - 0.5 * o.reply[0, 3])
            for j, code in zip(at, event, strict=True):
                scores[j] = rank[j] + 1.5 * EXPECTED[code]
                loc[j] = (0, j, paid[j] - 1, code)
            x = np.argmax(scores)
            for k, pk in enumerate(np.r_[d.prior[0], 1.0 - d.prior.sum()]):
                for i, key in loc.items():
                    pk *= (d.positive if k == i else d.null)[key]
                cond += pk
                if k == x:
                    u[k] += pk * np.array([d.revised[loc[k]] / d.positive[loc[k]], 1])
        np.testing.assert_allclose(u / cond, estimates[0, option], rtol=0, atol=2.0e-14)


@pytest.mark.parametrize("seed", range(34))
def test_paid(seed):
    d, s, a, o, r = inputs(seed, n=44, k=8)
    values = summarize(s, subsequent(s, o, d, 2.0))
    z = returns(values, 0.25, 7)
    t = settle(s.charges, z, 260, o)
    assert t.spent + o.cost.sum() <= 260 * len(o.cost)
    assert t.gain == z[s.index, t.actions].sum()
    assert np.all(s.plan[s.index, :, s.lead] == 0)
    names, widths = s.observed(o, r, 2.0)
    for idx in (t.actions, np.random.default_rng(seed).integers(0, s.plan.shape[1], len(s.lead))):
        paid = s.plan[s.index, idx]
        i, j = np.nonzero(paid)
        v = np.full(r.shape[:2] + (5,), np.nan)
        v[i, j] = r[i, j, paid[i, j] - 1]
        got = s.finish(o, paid, v, 2.0)
        np.testing.assert_array_equal(got, (names[s.index, idx], widths[s.index, idx]))
        assert np.all(got[1] > 0)
        np.testing.assert_array_equal(
            o.cost,
            np.minimum(
                384,
                np.minimum(np.array([64, 96, 128, 384])[o.width - 1], a["lengths"][s.index, s.lead])
                + a["question"]
                + 3,
            ),
        )


def test_invalid():
    d, s, a, o, r = inputs(0)
    with pytest.raises(ValueError):
        settle(s.charges, np.zeros_like(s.charges), 1, o)
    with pytest.raises(ValueError):
        update(s, o, d, np.array([[1.1, 0.0]]))
    with pytest.raises(ValueError):
        s.finish(o, np.ones_like(s.order), r[:, :, 0], 0.5)
    with pytest.raises(ValueError):
        s.first(a, o.width * 0, o.reply)
    with pytest.raises(ValueError):
        s.start(a, 500)
