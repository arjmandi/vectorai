from itertools import product

import numpy as np
import pytest

from src.offer import Menu
from src.offer_groups import BONUS, METHODS, SCALE, bid, components, pricing, tags
from src.opportunity import Distribution


def case(seed, k=4, n=1, w=2, h=15):
    r = np.random.default_rng(seed)

    def norm(shape):
        z = r.lognormal(0, 1.5, size=shape)
        return z / z.sum(-1, keepdims=True)

    s = (n, k, w, h)
    d = Distribution.make(
        norm((n, k + 1))[:, :k], r.random((n, k)), norm(s), norm(s), norm(s), r.random(s)
    ).verify()
    a = {"prior": r.normal(size=(n, k)), "head": r.normal(size=(n, k, 6))}
    m = Menu.from_order(a["prior"] + 2 * a["head"][:, :, 2], r.integers(10, 95, (n, k, w)))
    return a, m, d


def brute(a, d, m, h, method, eta):
    # Calculate joint probability of true source, observed ratings and answer quality
    # directly, with no change of probability measure.
    k = d.prior.shape[1]
    result = np.zeros((k, 2))
    t = m.plan[0, h]
    obs = [range(d.null.shape[-1]) if v else (-1,) for v in t]
    factor = 1 + eta * tags(m)[0]
    for event in product(*obs):
        score = np.full(k, -np.inf)
        rewards = np.zeros((k, 2))
        for i in range(k):
            pr = d.prior[0, i]
            for j in np.nonzero(t)[0]:
                if j != i:
                    pr *= d.null[0, j, t[j] - 1, event[j]]
            if t[i]:
                ind = (0, i, t[i] - 1, event[i])
                hit = pr * d.positive[ind]
                qual = pr * d.revised[ind]
                if method not in ("margin", "forced"):
                    qual = max(qual, pr * d.original[ind])
            elif t.any() and method in ("margin", "forced"):
                continue
            else:
                hit = pr
                qual = pr * d.cheap[0, i]
            score[i] = (qual + BONUS * hit) * (factor[i] if method == "tilt" else 1)
            if method == "margin":
                first = a["prior"][0, i] + 2 * a["head"][0, i, 2]
                bonus = (
                    1.5 * [-3, 6, 10.5, 13, 15.2][event[i] // 3]
                    if t[i]
                    else 0.15 * a["head"][0, i, 3]
                )
                score[i] = first + bonus
            rewards[i] = qual, hit
        j = np.argmax(score)
        result[j] += rewards[j]
    return result


@pytest.mark.parametrize("seed", range(60))
def test_exact(seed):
    a, m, d = case(seed)
    method = METHODS[seed % 5]
    price = 1 + seed // 6
    law = pricing(a, m, d, method, price)
    y = law.moments(m.plan)
    for i in (0, 1, 7, 9 + seed % 24):
        np.testing.assert_allclose(y[0, i], brute(a, d, m, i, method, price), atol=5e-14, rtol=0.0)


@pytest.mark.parametrize("seed", range(47))
def test_agree(seed):
    n, k = 5, 8
    a, m, d = case(seed, k, n, 4)
    force = bool(seed % 2)
    name = "forced" if force else "law"
    law = pricing(a, m, d, name)
    v = components(m, law.moments(m.plan))
    assert np.all(v[:, :, 0, :] <= 1.0 + 1e-14)
    z = m.estimate(d, BONUS, force)
    np.testing.assert_allclose(v[:, :, 0, 0] + BONUS * v[:, :, 0, 1], z, atol=5e-14, rtol=0)
    np.testing.assert_allclose(
        bid(m, v, name, BONUS, 0) / SCALE, z - z[:, :1], atol=0.50001 / SCALE, rtol=0
    )
    r = np.random.default_rng(seed)
    slots = r.integers(0, len(m.labels), n)
    bins = r.integers(0, 15, (n, k, 4))
    trials = m.plan[np.arange(n), slots]
    np.testing.assert_array_equal(law.replay(trials, bins), m.choose(d, slots, bins, BONUS, force))


@pytest.mark.parametrize("mode", METHODS)
def test_independent(mode):
    a, m, d = case(40, 8, 5, 4)
    r = np.random.default_rng(16)
    law = pricing(a, m, d, mode, 7)
    t = m.plan[np.arange(5), [0, 2, 47, 133, 135]]
    bins = r.integers(0, 15, (5, 8, 4))
    all_ = r.normal(size=(5, 8, 4, 8))
    old = law.replay(t, bins, all_)
    unseen = t[:, :, None] != np.arange(1, 5)
    bins[unseen] = -1
    all_[unseen] = np.nan
    np.testing.assert_array_equal(old, law.replay(t, bins, all_))
    bins[~unseen] = -1
    with pytest.raises(ValueError):
        law.replay(t, bins, all_)


@pytest.mark.parametrize(
    "bad", ["shape", "codes", "null", "price", "moment", "control", "weight", "amount"]
)
def test_inputs(bad):
    a, m, d = case(6)
    r = pricing(a, m, d, "law", 1)
    plan = m.plan.copy()
    with pytest.raises(ValueError):
        if bad == "shape":
            r.atom = r.atom[:, 1:]
        if bad == "codes":
            plan[0, 0, 1] = 7
        if bad == "null":
            r.atom[0, 0, 0, :, 1] += 0.003
        if bad == "price":
            r.atom[0, 0, 0, 0, 0] = np.inf
        if bad == "moment":
            r.initial[0, 0, 1] = 3
        if bad == "control":
            pricing(a, m, d, "law", -1)
        if bad == "weight":
            bid(m, components(m, r.moments(plan)), "law", -0.1, 1)
        if bad == "amount":
            bid(m, components(m, r.moments(plan)), "law", 2, 1e16)
        r.moments(plan)


def test_tie():
    a, m, d = case(3, 8, 6, 4)
    rule = pricing(a, m, d, "margin")
    rule.initial[..., 0] = rule.atom[..., 0] = 3.0
    y = rule.moments(m.plan)
    for b in range(6):
        for h, arms in enumerate(m.plan[b]):
            j = (arms > 0).argmax()
            assert np.count_nonzero(y[b, h, :, 1]) == 1
            assert np.isclose(y[b, h, j, 1], d.prior[b, j])
