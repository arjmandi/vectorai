from dataclasses import replace

import numpy as np
import pytest
from test_recovery import Model, example

from src.displacement_bids import (
    INITIAL,
    PREVIOUS,
    RANK,
    Plan,
    paid_request,
    resolve,
    select,
)
from src.recovery import Context


class Alternative:
    def predict(self, x, prediction_type, thread_count):
        assert np.isfinite(x).all()
        return np.tanh(x[:, 1] + x[:, -2]) - 1


@pytest.mark.parametrize("seed", range(270))
def test_visible_pricing_only(seed):
    g, a = example(seed, 1 + seed % 15)
    c = Context(a)
    k = seed % 5
    initial = f"fixed{k}" if seed % 3 == 0 else f"{INITIAL[k]}-96"
    task = (*PREVIOUS, "all", "instant", "quarter_rare")[seed % 6]
    cfg = Plan(
        initial,
        task,
        (0.0, 0.25, 1.0)[seed % 3],
        int(g.choice(RANK)),
        0 if seed == 69 else int(g.integers(10, 500)),
        "direct" if seed % 2 else "core",
        float(g.choice([1.5, 2.25])),
        -0.5,
        float(g.choice([-2.0, 0.0, 2.0])),
        float(g.choice([0, 2, 4])),
    )
    models = {k: Model() for k in ("answer", "local", *PREVIOUS)}
    models.update(
        {k: (Model(), Alternative()) for k in ("lift", "extend", "instant", "all", "quarter_rare")}
    )
    data = g.normal(size=(*c.costs.shape, 5)).astype("f")
    data[..., 0] = g.integers(0, 10, c.costs.shape)
    data[..., 1] = data[..., 0] + g.integers(1, 25, c.costs.shape)
    ledger = np.zeros_like(c.costs)
    calls = []

    def pay(i, j, w):
        calls.append(len(i))
        np.add.at(ledger, (i, j, w - 1), 1)
        assert ledger.max() == 1
        assert (ledger * c.costs).sum() <= cfg.cap * c.n
        return data[i, j, w - 1], c.costs[i, j, w - 1]

    w, mask, rank, width, answer, count, bill = paid_request(a, cfg, models, pay)
    np.testing.assert_array_equal(bill, (ledger * c.costs).sum((1, 2)))
    np.testing.assert_array_equal(count, ledger.sum((1, 2)))
    assert len(calls) <= 2 and not (mask[c.r, c.first] & (w == 4)).any()
    for i in c.r:
        choices = []
        for j in range(c.m):
            v = np.flatnonzero(ledger[i, j])
            if not len(v):
                continue
            h = v[-1]
            y = data[i, j, h]
            val = a["prior"][i, j] + cfg.z * (y[2] - 0.5 * y[3]) + cfg.u * a["head"][i, j, 2]
            if h < 3:
                val += cfg.adjust
            if c.rank[i, j] >= 3:
                val += cfg.shift
            choices.append((val, -j, h))
        if choices:
            _, neg, k = max(choices)
            assert rank[i] == -neg and width[i] == k + 1
            np.testing.assert_array_equal(answer[i], data[i, -neg, k])
        else:
            assert rank[i] == c.first[i] and width[i] == 0
            assert answer[i, 0] == a["starts"][i, c.first[i]]


def test_reject_bad_charge():
    _, a = example(2, 4)
    cfg = Plan("fixed1", "instant", 0.25, 0, 256)
    with pytest.raises(ValueError):
        paid_request(a, cfg, {}, lambda *args: (np.zeros((4, 5)), np.zeros(4)))
    with pytest.raises(ValueError):
        paid_request(a, replace(cfg, cap=-1), {}, None)
    c = Context(a)
    with pytest.raises(ValueError):
        select(c, cfg, None, (np.array([np.nan]), np.zeros(1)), [c.r])
    with pytest.raises(ValueError):
        resolve(c, None, None, (None, None, None), (0.0, 0.0, 0.0, 0.0))


def test_nonpositive_bids_cannot_force_a_purchase():
    _, a = example(92, 9)
    c = Context(a)
    cfg = Plan("fixed1", "quarter", 1.0, 7, 340)
    w = c.literal(np.ones(c.n, int))
    assert not select(c, cfg, w, (np.zeros((9, 8)), np.ones((9, 8))), [c.r]).any()
