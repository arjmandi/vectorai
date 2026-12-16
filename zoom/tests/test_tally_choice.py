from dataclasses import asdict, replace

import numpy as np
import pytest

from src.census import solve
from src.enumeration import Example, Request, canonical, intervals
from src.enumeration_price import MINIMUM, PRICES, Parameters, counts
from src.membership import prices, vocabulary
from src.tally_choice import (
    SETTINGS,
    Decision,
    Score,
    Search,
    best,
    release,
    select,
    sweep,
    weights,
)
from src.tally_data import STAGES


def example(n):
    x = Request(
        ("Who",), tuple(["a", "name", "the", "name", "?", "he", "also", "spoke", "of", "them"][:n])
    )
    return Example(str(n), x, tuple([0, 1, 1, 2, 0, 0, 1, 2, 0, 0][:n]))


@pytest.mark.parametrize("seed", range(16))
def test_grid(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 10
    ex = example(n)
    gold = canonical(ex.x, intervals(ex.tags))
    raw = rng.normal(size=(n, 2)) * [0.0, 0.1, 1.0, 10.0][seed % 4]
    head = rng.normal(size=4)
    t = solve(raw, vocabulary(ex.x.words), MINIMUM)
    table = sweep(t, head, ex.x, gold)
    prior = weights(t.logz, head)
    assert table.shape == (65, 13, 3)
    for i, params in enumerate(SETTINGS):
        w = t.mixture(head, *params)
        assert np.allclose(prior[i], w, atol=1.0e-13)
        plan = t.plan(w)
        for j, p in enumerate(PRICES):
            names = canonical(ex.x, t.spans[plan.choose(p)])
            assert np.array_equal(table[i, j], counts(gold, names))


def test_releases():
    raw = np.array([[0.4, 0.4, 0.4], [0.7, 0.3, 0.2], [0.0, 0.0, 0.0], [0.6, 0.6, 0.1]])
    e = np.array([0.5, 0.4, 1.0, 0.6])
    for n in (1, 2, 3):
        part = raw[:, :n]
        out = release(part, e)
        for i in range(len(e)):
            assert np.array_equal(out[i], prices(part[i], e[i]).release)
    with pytest.raises(ValueError):
        release(raw[:, :0], e)


@pytest.mark.parametrize("seed", range(10))
def test_frozen_calibration(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed
    ex = example(n)
    raw = rng.standard_normal((3, n, 2)), rng.standard_normal((3, 4))
    for k, depth in enumerate(STAGES):
        d = Decision(depth, 1, trust=1.0, head=1.5, temperature=0.75, fee=-1.0, null=0.5, price=0.3)
        assert Decision.parse({k: str(v) for k, v in asdict(d).items()}) == d
        reference = Parameters("any", 0.75, -1.0, 0.5, 0.3)
        assert d.ablate().decide(ex.x, raw) == reference.decide(
            ex.x, raw[0][k], ("strict", "center", "wide")
        )
        chosen = d.decide(ex.x, raw)
        assert set(chosen["strict"]) <= set(chosen["center"]) <= set(chosen["wide"])
        path = Decision(depth, 1, fee=-1.0, bonus=0.5, path=True)
        other = Parameters("path", fee=-1.0, bonus=0.5)
        assert path.decide(ex.x, raw) == other.decide(ex.x, raw[0][k], ("strict", "center", "wide"))


def test_rank():
    g = Search()
    with pytest.raises(ValueError):
        list(g.options(4, 1))
    g.add(example(8), np.zeros((8, 2)), np.zeros(4))
    all_options = list(g.options(4, 1))
    assert len(all_options) == 8230
    chosen = best(all_options)
    assert chosen["ordinary"].dec.trust == 0 and chosen["count"].dec.trust > 0
    assert chosen["head"].dec.trust == 1 and chosen["path"].dec.path
    table = {}
    for epoch in range(1, 5):
        for depth in STAGES:
            table[epoch, depth] = {
                k: Score(
                    replace(v.dec, epoch=epoch, depth=depth),
                    int(epoch == (2 if k == "count" else 3)),
                    1,
                    0,
                    2,
                )
                for k, v in chosen.items()
            }
    active = select(table)
    assert len(active) == 18
    assert all(v.epoch == (3 if k.endswith("_free") else 2) for k, v in active.items())
    assert active["count12"].ablate() == active["ablate12"]
    assert active["count4"].depth == 4


def test_wrong_grid():
    for k in (
        {"trust": -0.2},
        {"price": 0.17},
        {"path": True, "trust": 1.0},
        {"bonus": 8.0, "path": True},
    ):
        with pytest.raises(ValueError):
            Decision(12, 1, **k)
    with pytest.raises(ValueError):
        Decision(7, 1)
    with pytest.raises(ValueError):
        weights(np.zeros(4), np.zeros(3))
