from dataclasses import replace
from itertools import product

import numpy as np
import pytest
from scipy.special import expit, softmax

from src.beacon import locate
from src.beacon_field import PRICES, SIZE, estimate
from src.beacon_stats import QUALITY
from src.chime_fit import positions
from src.tilt import FEES, GATES, SLOPES, Inputs, Policy, access, check_cost, gains, weights
from src.tilt_grid import SCALE, events, grades, preference
from src.verdict import Forecast
from src.verdict_grade import Answers
from tests.test_verdict import sample


class View:
    def __init__(self, y):
        self.y = y

    def chance(self, clock, mode, i, j, reply):
        assert mode == "direct"
        v = self.y["prior"][i, j]
        return expit((2 if clock == "winner" else 3) * v + 0.2 * reply[:, 2] - 1)


def example(seed=72, n=51):
    y, raw, law = sample(seed, n)
    rng = np.random.default_rng(seed)
    pred = softmax(rng.normal(size=(2, n, 8)), axis=-1)
    est = estimate(y, pred, rng.random(n), np.zeros((n, 5, 4)))
    score = np.round(rng.random((n, 8, 2)) * 16) / 16
    source = rng.integers(0, 9, (n, 1)) == np.arange(8)
    book = Answers.make(y, raw, score, source, np.arange(n))
    return Inputs(View(y), est, law), raw, book


@pytest.mark.parametrize("seed", range(16))
def test_upper(seed):
    rng = np.random.default_rng(seed)
    n = 2
    null = softmax(rng.normal(size=(n, 8, 2)), axis=-1)
    pay = rng.random(null.shape)
    base = rng.random((n, 8)) * (pay * null).sum(2)
    f = Forecast(base, pay, null, None, None, None)
    pointer = rng.integers(0, 8, n)
    actual, limit = gains(f, pointer)
    for i in range(n):
        best = 0
        for indices in product((0, 1), repeat=8):
            ix = i, np.arange(8), indices
            best += pay[ix].max() * null[ix].prod()
        assert actual[i] == pytest.approx(best - base[i, pointer[i]])
        assert 0 <= actual[i] <= limit[i]


@pytest.mark.parametrize("seed", range(8))
def test_every_cell(seed):
    x, raw, book = example(108 + seed, 15)
    clock = ("winner", "source")[seed % 2]
    u, v = ((2, 32), (0, 0), (2, 2), (0, 2))[seed // 2]
    gate = GATES[seed % 6]
    risk = x.risk(gate, clock, u, v)
    prob = x.view.chance(clock, "direct", *positions(x.y), raw.reshape(-1, 7)).reshape(book.n, 8)
    starts = [0] if gate == "start" else [0, 34, 46, 60]
    prices = [0, 37, 46, 58]
    tilt = [0, 4, 16]
    data = events(
        book, x.y, raw, x, prob, clock, u, v, [PRICES[j] for j in prices], [SLOPES[j] for j in tilt]
    )
    table = data.metrics(risk, [FEES[j] for j in starts])
    assert len(data.values) <= book.n * 8 * 7
    for (ia, a), (ib, b), (it, t) in product(enumerate(starts), enumerate(prices), enumerate(tilt)):
        r = Policy(clock, u, v, gate, a, b, t)
        reply = access(x, r, raw)
        check_cost(x, reply, SIZE[reply.act.mask])
        z = book.score(reply.act.mask, reply.code)
        res = table.data[ia, ib, it]
        assert res[0] == z["reads"].sum() and res[1] == z["tokens"].sum()
        for j, key in enumerate(QUALITY):
            values = z["source_delta" if key == "source_delta" else "f1_delta"][book.flags[:, j]]
            assert res[2 + j] == int(values.sum() * SCALE)
            assert res[6 + j] == int(np.abs(values).sum() * SCALE)
    for offset in (True, False):
        stats, proposals = table.select(offset, gate == "start")
        assert stats["points"] == len(starts) * len(prices) * (len(tilt) if offset else 1)
        for t in proposals:
            r = Policy(clock, u, v, gate, starts[t["start"]], prices[t["step"]], tilt[t["tilt"]])
            reply = access(x, r, raw)
            assert t["reads"] == SIZE[reply.act.mask].mean()
            assert t["tokens"] == reply.act.billed.mean()
            assert len(preference(t)) == 5


@pytest.mark.parametrize("seed", range(9))
def test_separated(seed):
    x, raw, book = example(seed + 44)
    r = Policy("source", 2, 32, "integral", 33, 42, 0)
    a = access(x, r, raw)
    b = access(x, replace(r, tilt=16), raw)
    np.testing.assert_array_equal(a.act.trace, b.act.trace)
    w = weights(x.est.order, 2, 32)
    i = np.arange(book.n)
    assert np.all(w[i, a.code // 2] <= w[i, b.code // 2])
    skipped = a.act.mask == 0
    np.testing.assert_array_equal(a.code[skipped], 2 * locate(x.y)[skipped])
    other = raw.copy()
    other[:, :, 2] += 100 * ((a.act.mask[:, None] & (1 << np.arange(8))) == 0)
    c = access(x, r, other)
    np.testing.assert_array_equal(c.act.trace, a.act.trace)
    np.testing.assert_array_equal(c.code, a.code)


def test_checks():
    x, raw, b = example()
    with pytest.raises(ValueError):
        access(x, Policy("winner", 2, 32, "start", 3, 7, 0), raw)
    with pytest.raises(ValueError):
        access(x, Policy("other", 2, 32, "change", 2, 1, 1), raw)
    with pytest.raises(ValueError):
        access(x, Policy("winner", 2, 32, "gap", 1, -1, 0), raw)
    with pytest.raises(ValueError):
        grades(replace(b, quality=b.quality * 1.1))
