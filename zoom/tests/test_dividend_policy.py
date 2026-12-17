from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.dividend import QUOTES, Context, One, address, risk
from src.dividend_grade import replace_quote
from src.dividend_policy import Opening, Policy, Schedule
from src.feather_grade import Quote
from src.overtake import FEES, PRICES, fit
from src.overtake_grid import Paths
from src.rescue import Mixed
from src.tilt import weights
from tests.test_rescue import inventory


@pytest.mark.parametrize("seed", range(6))
def test_late_purchase(seed):
    a, b, raw, book = inventory(seed)
    y = a.y
    n = len(raw)
    context = Context.make(y, np.ones((n, 8, 16)), np.ones((n, 8, 75)))
    dummy = SimpleNamespace(predict=lambda x, m: np.full(len(x), 0.22))
    source = book.truth[:, ::2]
    items = Opening(Mixed(a, b, 0.75, 1.0), fit(raw, source), context, dict.fromkeys(QUOTES, dummy))
    expected = Paths(items, raw)
    for site in ("locator", "probability"):
        rank = address(items.p, a.leader, site)
        for k in (0, len(FEES) // 2, len(FEES) - 1):
            t = Policy("field", "trade", "shortfall", 2, 8, 4, k, len(PRICES) // 2)
            rule = Schedule("equilibrium", site, "hybrid", t)
            read = One(y["lengths"], lambda i, j: np.tile([0, 1, 0.1, 0.2, 0.3, 0.4], (len(i), 1)))
            decision = items.replay_selected(rule, raw, read)
            fee = FEES[t.start]
            w = weights(items.locator, t.u, t.v)
            value = risk(items.p, w, rank, np.full(n, 0.22))
            full = expected.get(t.rule, t.u, t.v, t.tilt).simulate(rank, value, fee, PRICES[t.step])
            for observed, former in zip(
                (decision.act.mask, decision.code, decision.act.trace), full, strict=True
            ):
                np.testing.assert_array_equal(observed, former)
            if k == 0:
                assert (read.rank < 0).all()
            else:
                if (read.rank >= 0).any():
                    with pytest.raises(ValueError):
                        items.replay_selected(rule, raw, read)


@pytest.mark.parametrize("seed", range(5))
def test_single_change(seed):
    _, _, raw, b = inventory(seed)
    i = np.arange(b.n)
    rank = b.winner
    yes = b.truth[i, 2 * rank]
    q = Quote(
        np.column_stack((rank, raw[i, rank, :2])).astype("i8"),
        np.column_stack((np.zeros(b.n), np.full(b.n, 0.3), yes, yes * 0.3)),
    )
    other = replace_quote(b, rank, q, raw)
    assert other.same[i, 2 * rank].all()
    np.testing.assert_array_equal(b.quality[:, 1::2], other.quality[:, 1::2])
    np.testing.assert_allclose(other.quality[i, 2 * rank], 0.3)
    assert np.count_nonzero(b.quality != other.quality) == b.n
    with pytest.raises(ValueError):
        replace_quote(b, rank, replace(q, coords=q.coords + 1), raw)
