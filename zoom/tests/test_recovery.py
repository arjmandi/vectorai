from itertools import product

import numpy as np
import pytest

from src.opportunity import fees
from src.recovery import ATTENTION, OPEN, SCALE, TARGETS, Context, Recipe
from src.recovery_service import serve


def example(seed, n=13):
    g = np.random.default_rng(seed)
    lengths = g.integers(10, 700, size=(n, 8))
    starts = g.integers(0, 8, size=(n, 8))
    sizes = g.integers(1, 3, size=starts.shape)
    head = g.normal(size=(n, 8, 6)).astype("f")
    head[:, :, 0] = starts
    head[:, :, 1] = starts + sizes
    a = dict(
        prior=g.normal(size=(n, 8)),
        lengths=lengths,
        question=g.integers(1, 26, size=n),
        lead=g.integers(1000, 3000, n),
        head=head,
        starts=starts,
        ends=starts + sizes,
        initial=g.integers(1000, 3000, (n, 8)),
        last=g.integers(1000, 3000, (n, 8)),
    )
    return g, a


class Model:
    def predict(self, x, prediction_type, thread_count):
        assert prediction_type == "RawFormulaVal" and np.isfinite(x).all()
        return np.tanh(x[:, 0] + x[:, 4] + x[:, -1] + x[:, -3])


@pytest.mark.parametrize("seed", range(240))
def test_controller(seed):
    g, a = example(seed)
    c = Context(a)
    k = Recipe(
        g.choice(
            ["fixed0", "fixed1", "fixed2", "fixed3", "fixed4", "tuple-80", "answer-96", "local-112"]
        ),
        g.choice([*TARGETS, "gap"]),
        g.choice(["core", "once", "direct", "round", "bare"]),
        int(g.choice(ATTENTION)),
        int(g.choice([0, 72, 80, 96, 120, 128, 160, 320, 500, 4096])),
        float(g.choice([1.5, 2.25])),
        float(g.choice([0.0, -0.5])),
        float(g.choice([-2.0, 0.0, 2.0])),
    )
    models = {key: Model() for key in (*OPEN, *TARGETS)}
    cost = fees(a["lengths"], a["question"])
    trace = np.zeros_like(cost)
    raw = g.normal(size=(*cost.shape, 5)).astype("f")
    raw[:, :, :, 0] = g.integers(0, 4, cost.shape)
    raw[:, :, :, 1] = raw[:, :, :, 0] + g.integers(1, 4, cost.shape)

    def pay(i, j, w):
        np.add.at(trace, (i, j, w - 1), 1)
        assert trace.max() == 1
        assert (trace * cost).sum() <= k.cap * c.n
        return raw[i, j, w - 1], cost[i, j, w - 1]

    z = serve(a, k, models, pay)
    assert ((trace * cost).sum((1, 2)) == z.answer.tokens).all()
    assert (trace.sum((1, 2)) == z.answer.visits).all()
    assert (trace.sum(2) <= 2).all() and (trace[:, :, :3].sum(2) <= 1).all()
    first = trace.sum(2) > 1
    assert np.array_equal(first.any(1), z.repeated)
    if k.solver == "once":
        assert not z.repeated.any()
    assert (trace.sum(2) > 1).sum() == z.repeated.sum()
    assert (z.second * c.full).sum() + z.cost_first == z.answer.tokens.sum()
    assert z.cost_return == (first * c.full).sum()
    assert z.answer.rounds <= 2
    for i in range(c.n):
        candidates = []
        for j in range(8):
            w = np.flatnonzero(trace[i, j])
            if not len(w):
                continue
            h = w[-1]
            obs = raw[i, j, h]
            value = a["prior"][i, j] + k.z * (obs[2] - 0.5 * obs[3]) + k.u * a["head"][i, j, 2]
            if h != 3:
                value += k.adjust
            candidates.append((value, -j, h))
        if candidates:
            _, neg, h = max(candidates)
            assert z.answer.rank[i] == -neg and z.answer.paid[i] == h + 1
            assert np.array_equal(raw[i, -neg, h, :2], [z.answer.left[i], z.answer.right[i]])
        else:
            assert z.answer.rank[i] == c.first[i] and z.answer.paid[i] == 0
            assert z.answer.left[i] == a["starts"][i, c.first[i]]


@pytest.mark.parametrize("seed", range(95))
def test_joint_price(seed):
    g, a = example(seed, 1)
    c = Context(a)
    w = c.literal(np.array([seed % 5]))
    cap = int(g.integers(0, 1600)) + int(c.front[c.r, w][0])
    premium = ATTENTION[seed % len(ATTENTION)]
    value = g.random((1, 8))
    val = np.rint(value * SCALE * (1 + premium * c.stress)).astype("i")
    for mode in ("core", "once"):
        mask = c.buy(w, value, cap, premium, [c.r], mode)
        assert not (mask[0, c.first[0]] and (w[0] == 4 or mode == "once"))
        opts = np.array(list(product([0, 1], repeat=8)))
        if mode == "once" or w[0] == 4:
            opts = opts[opts[:, c.first[0]] == 0]
        legal = opts[(opts * c.full).sum(1) <= cap - c.front[0, w[0]]]
        assert (val * mask).sum() == (val * legal).sum(1).max()


def test_reject_bad_payments():
    g, a = example(3)
    p = Recipe("fixed1", "gap", "core", 7, 128)

    def wrong(i, j, w):
        return np.ones((len(i), 5), "f"), np.ones(len(i), "i")

    with pytest.raises(ValueError):
        serve(a, p, {}, wrong)
    with pytest.raises(ValueError):
        serve(a, Recipe("fixed1", "gap", "core", 7, -1), {}, wrong)
