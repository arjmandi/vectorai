import itertools

import numpy as np
import pytest

from src.accounts import Account, best_ratio, choose, features, field, objective

pytest.importorskip("pybind11")


@pytest.mark.parametrize("seed", range(47))
def test_conditional_fractional_optimum(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 9
    cost = rng.integers(1, 11, n).astype(float)
    unary = rng.integers(0, 20, n).astype(float)
    pair = rng.integers(0, 5, n - 1).astype(float)
    required = rng.choice(n, size=(seed % 3), replace=False).tolist()
    masks = np.array(list(itertools.product([False, True], repeat=n)))
    masks = masks[masks[:, required].all(1)]
    f = field(cost, unary, pair, required)
    active = np.isinf(f)
    base = objective(active, unary, pair)
    total = cost[active].sum()
    ratio = []
    prev = set(required)
    for k in [1, 3, 7, 18, 53, 119]:
        t = best_ratio(cost, f, k + total, base)
        exact = max(objective(x, unary, pair) / (k + x @ cost) for x in masks)
        assert abs(t - exact) < 1.0e-10
        x = f > t + 1.0e-11
        assert abs(objective(x, unary, pair) / (k + x @ cost) - exact) < 1.0e-10
        current = set(np.flatnonzero(x))
        assert prev.issubset(current)
        prev = current
        ratio.append(t)
    assert np.all(np.diff(ratio) <= 1.0e-12)
    visible = choose(cost, f, 17 + total, t, required)
    assert set(required).issubset(visible)
    assert cost[list(visible)].sum() <= 17 + total


def test_reversible_addressing():
    pytest.importorskip("nltk")
    raw = "  The U.S. district in N.D. Texas opened. The parties agreed.\n \nNothing else followed.   "
    d = Account.parse(raw)
    assert len(d.words) == 3
    assert all(raw[a:b] == s for (a, b), s in zip(d.spans, d.pieces, strict=True))
    assert d.show((0, 2)) == "The U.S. district in N.D. Texas opened. Nothing else followed."
    assert np.isfinite(features(d)).all()
    with pytest.raises(ValueError):
        d.show((0, 0))
    with pytest.raises(ValueError):
        d.show((1, 0))


def test_cap_clipping_heuristic():
    # The affordable view may split a pair. It need not maximize credit under the cap.
    cost = [4, 4, 3]
    u = field(cost, [0, 0, 1], [9, 0])
    assert choose(cost, u, 4) == (0,)
    assert choose(cost, u, 8) == (0, 1)
    assert choose(cost, u, 7, required=[2]) == (0, 2)
