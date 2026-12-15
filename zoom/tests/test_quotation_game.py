import numpy as np
import pytest

from src.quotation_check import Answers, verify_monotone
from src.quotation_flow import Layout, totals
from src.quotation_game import Market
from src.quotation_heads import FAMILY, SEEDS, curve, serve
from src.subview import Pieces


@pytest.mark.parametrize("seed", range(47))
def test_offers(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 10))
    cost = rng.integers(1, 13, n)
    cost[0] += 9
    view = np.arange(cost.sum()) + np.repeat(np.arange(n), cost)
    q = Layout.build(view, np.ones(len(view), int))
    cap = 8 * np.arange(1, 1 + len(q.share))
    x = rng.integers(0, 5, len(view))
    y = rng.integers(0, 5, 16)
    gold = Pieces.from_terms(x, y, q.term)
    scale = 2 / (len(x) + len(y))
    parts = Pieces.from_terms(x, y, np.add.reduceat(np.ones(len(x), int), np.arange(0, len(x), 8)))
    v = scale * parts.responses()
    tab = np.stack([v] * 6)
    local = totals(np.stack([cost, cost]))
    market = Market.from_field(q, tab, local)
    plan, _, _ = market.serve(q.sizes, cap)
    texts = [x[q.owners == i].tolist() for i in range(n)]
    ans = Answers.make(texts, y.tolist(), q, cap, rng, plan)
    grade = ans.metrics(plan)
    assert grade["regret"].min() >= -1e-10
    arrays = {}
    for mode in FAMILY:
        for k in SEEDS:
            stem = f"{mode}.{k}."
            arrays[stem + "rates"] = rng.random((n, 10))
            arrays[stem + "shares"] = np.full(10, 0.1)
            arrays[stem + "h"] = gold.h * scale
            arrays[stem + "d"] = gold.d * scale
    field = curve(arrays, q.term)
    verify_monotone(field, 1.0e-10)
    assert np.allclose(field[0], ans.completion())
    choice = serve(cost, cap, field)
    quality = ans.metrics(choice)
    assert not quality["lost"].any()
    predicted = field[0, choice].sum(1)
    assert predicted[0] + 1e-10 >= predicted[-3]
    # Even perfect interval grades can lead to worse actual choices off the interval.
    if seed == 4:
        assert quality["area"][0] + 1e-10 < quality["area"][-3]
    assert np.isclose(ans.errors(field)["full"][0], 0.0)
    assert np.allclose(field[0], field[1])
