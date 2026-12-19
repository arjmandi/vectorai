from types import SimpleNamespace

import numpy as np
import pytest

from src.opportunity import fees
from src.paid_spans import Ledger, visible


def example(seed):
    g = np.random.default_rng(seed)
    n = 21
    lens = g.integers(1, 386, (n, 8))
    a = dict(
        lengths=lens,
        question=g.integers(1, 42, n),
        prior=g.normal(size=(n, 8)),
        starts=g.integers(0, 200, (n, 8)),
    )
    a["ends"] = a["starts"] + 7
    z = g.normal(size=(n, 8, 4, 5))
    z[:, :, :, 0] = g.integers(1, 1200, z.shape[:3])
    z[:, :, :, 1] = z[:, :, :, 0] + 13
    rate = fees(lens, a["question"])
    events = []

    def call(i, j, w):
        events.extend(zip(i, j, w, strict=True))
        return z[i, j, w - 1], rate[i, j, w - 1]

    return a, z, rate, events, call


@pytest.mark.parametrize("seed", range(47))
def test_positions(seed):
    g = np.random.default_rng(seed)
    a, z, r, events, reader = example(seed)
    agent = Ledger(a, 4096, reader)
    widths = g.integers(0, 5, a["prior"].shape)
    split = g.random(widths.shape) > 0.5
    agent.purchase(np.where(split, widths, 0))
    agent.purchase(np.where(~split, widths, 0))
    i, j = np.nonzero(widths)
    assert sorted(events) == list(zip(i, j, widths[i, j], strict=True))
    assert np.isnan(agent.reply[widths == 0]).all()
    np.testing.assert_array_equal(agent.reply[i, j], z[i, j, widths[i, j] - 1])
    ids = g.integers(8, size=len(a["prior"]))
    pos = np.arange(len(ids))
    paid = np.where(g.random(len(ids)) > 0.5, widths[pos, ids], 0)
    answer = agent.finish(a, ids, paid)
    got = np.where(paid, z[pos, ids, paid - 1, 0], a["starts"][pos, ids])
    np.testing.assert_array_equal(got, answer.left)
    np.testing.assert_array_equal(got + np.where(paid, 13, 7), answer.right)
    np.testing.assert_array_equal(answer.visits, (widths > 0).sum(1))
    np.testing.assert_array_equal(answer.second, ((widths > 0) & (~split)).sum(1))
    np.testing.assert_array_equal(
        answer.tokens, np.bincount(i, r[i, j, widths[i, j] - 1], minlength=len(ids))
    )
    with pytest.raises(ValueError):
        agent.purchase(widths)
    with pytest.raises(ArithmeticError):
        agent.finish(a, ids, 1 + widths[pos, ids] % 4)


def test_refuse_before_paying():
    a, _, _, events, read = example(3)
    agent = Ledger(a, 0, read)
    empty = np.zeros_like(agent.order)
    agent.purchase(empty)
    with pytest.raises(ArithmeticError):
        agent.purchase(empty + 1)
    assert len(events) == 0
    assert agent.rounds == 0
    for bad in (empty + 5, empty - 1, empty[1:], empty.astype(float)):
        with pytest.raises(ValueError):
            agent.purchase(bad)
    assert not events


@pytest.mark.parametrize("error", ("price", "answer", "nonfinite", "empty"))
def test_invoices(error):
    a, _, _, _, read = example(2)

    def wrong(*args):
        reply, cost = read(*args)
        if error == "price":
            cost[-1] += 1
        if error == "answer":
            reply = reply[:, :4]
        if error == "nonfinite":
            reply[-1, 3] = np.nan
        if error == "empty":
            reply[-1, 1] = reply[-1, 0]
        return reply, cost

    x = Ledger(a, 1024, wrong)
    with pytest.raises(ArithmeticError):
        x.purchase(np.ones_like(x.order))
    assert not x.tokens.any()


def test_visibility():
    d = SimpleNamespace(
        ptr=np.array([0, 2, 7]),
        token=np.arange(7),
        spans=np.arange(14).reshape((7, 2)),
        length=np.array([2, 5]),
    )
    ids = np.array([[1, 0], [0, 1]])
    x = np.zeros((2, 2, 6))
    x[:, :, 1] = d.length[ids]
    a = visible(d, d, ids, np.ones_like(ids), x)
    np.testing.assert_array_equal(a["last"], [[6, 1], [1, 6]])
    np.testing.assert_array_equal(a["initial"], [[2, 0], [0, 2]])
    np.testing.assert_array_equal(a["starts"], 2 * a["initial"])
    np.testing.assert_array_equal(a["ends"], 2 * a["last"] + 1)
    np.testing.assert_array_equal(a["lead"], [0, 2])
    x[0, 0, 0] = -1
    with pytest.raises(ValueError):
        visible(d, d, ids, np.ones_like(ids), x)
