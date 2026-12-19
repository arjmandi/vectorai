from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logit

from src.accord import (
    CONTROL,
    CURRENT,
    FIXED,
    NAMES,
    PLANS,
    PRIMARY,
    VOTES,
    Client,
    Plan,
    fixed,
    odds,
)
from src.beacon import strength
from src.beacon_field import POWERS
from src.chime_fit import positions
from src.dividend import QUOTES, Context, One, separate
from src.dividend_policy import Opening
from src.overtake import FEES, PREMIUMS, PRICES, fit
from src.overtake_grid import Grid, Paths
from src.rescue import Mixed
from src.rescue_policy import winners
from src.tilt import weights
from src.trail import Access
from tests.test_rescue import inventory


def fixture(seed):
    a, b, raw, book = inventory(seed)
    y = a.y
    n = len(raw)
    rng = np.random.default_rng(seed)
    prob = rng.uniform(0.01, 0.99, (n, 8))
    b.after = lambda i, j, packet: prob[i, j]
    x = Mixed(a, b, 0.75, 1.0)
    context = Context.make(y, np.ones((n, 8, 16)), np.ones((n, 8, 75)))
    dummy = SimpleNamespace(predict=lambda z, method: z[:, 2])
    s = rng.uniform(0, 0.07, n)
    packets = np.zeros((n, 6))
    packets[:, 1] = 1
    packets[:, 2] = s
    base = Opening(x, fit(raw, book.truth[:, ::2]), context, dict.fromkeys(QUOTES, dummy))

    def factory():
        return One(y["lengths"], lambda i, j: packets[i])

    return base, raw, s, factory


def values(base, raw, w, vote):
    b, a, informed = VOTES[vote]
    model = base.x.rich if informed else base.x.weak
    q = model.after(*positions(base.y), raw.reshape(-1, 7)).reshape(-1, 8)
    return strength(base.y, raw) + b * np.log(w) + a * logit(q)


@pytest.mark.parametrize("seed", range(6))
def test_purchases_and_votes(seed):
    base, raw, s, quotes = fixture(seed)
    path = Paths(base, raw).get("trade", 2, 8, 4)
    j = base.p.argmax(1)
    w = weights(base.locator, 2, 8)
    away, here = separate(base.p, w, j)
    for key, plan in PLANS.items():
        client = Client(base, plan)
        quote = quotes()
        actual = client.simulate(raw, quote)
        np.testing.assert_array_equal(
            quote.rank, np.where(plan.eta * away <= FEES[plan.start], j, -1)
        )
        v = values(base, raw, w, plan.vote)
        grid = Grid(path.order, winners(v, path.order), path.bids)
        answer = grid.simulate(j, plan.eta * away + here * s, FEES[plan.start], PRICES[plan.step])
        for a, b in zip((actual.act.mask, actual.code, actual.act.trace), answer, strict=True):
            np.testing.assert_array_equal(a, b)
        if key == CONTROL:
            previous = base.replay_selected(plan.schedule(), raw, quotes())
            np.testing.assert_array_equal(previous.code, actual.code)
            np.testing.assert_array_equal(previous.act.trace, actual.act.trace)


@pytest.mark.parametrize("seed", range(3))
def test_freeze_each_prefix(seed):
    base, raw, _, _ = fixture(seed)
    assert len(set(CURRENT)) == len(CURRENT) == len(NAMES) + 448
    assert PLANS[PRIMARY] == Plan()
    results = set()
    for u, v in PREMIUMS:
        endpoint = Access(raw)
        w = weights(base.locator, u, v)
        rank = np.argsort(-base.p * w, axis=1, kind="stable").argsort(1)
        for key, ans in fixed(base, u, v, endpoint):
            results.add(key)
            a, b, vote, depth = FIXED[key]
            assert (u, v, endpoint.round) == (a, b, depth)
            expected = np.where(rank < depth, values(base, raw, w, vote), -np.inf).argmax(1)
            np.testing.assert_array_equal(2 * expected + 1, ans.code)
            np.testing.assert_array_equal(ans.act.mask, np.sum((rank < depth) * POWERS, axis=1))
    assert results == set(FIXED)


def test_invalid():
    for value in (0, 1, -1, 2, np.inf, np.nan):
        with pytest.raises(ValueError):
            odds(np.array([0.3, value]))
    for plan in (Plan(-0.2), Plan(np.nan), Plan(1.1), Plan(start=999), Plan(vote="other")):
        with pytest.raises(ValueError):
            plan.schedule()
