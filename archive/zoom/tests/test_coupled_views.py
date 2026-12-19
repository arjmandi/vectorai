from itertools import product

import numpy as np
import pytest

from src.claim_mask import Requirements
from src.coupled_views import Planner, plan


@pytest.mark.parametrize("seed", range(200))
def test_exhaustive_joint_upper_bound(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(1, 8))
    k = int(g.integers(1, 5))
    cost = g.integers(1, 17, n)
    caps = np.sort(g.integers(0, cost.sum() + 1, k))
    p = g.integers(1, 20, n) / 20
    q = p if seed % 3 == 0 else p + (1 - p) * g.integers(0, 20, n) / 20
    law = Requirements(p, q, cost)
    reveal = np.array(list(product(range(k + 1), repeat=n)))
    masks = reveal[:, None, :] <= np.arange(k)[:, None]
    allowed = (masks @ cost <= caps).all(1)
    blank = np.prod(1 - p)
    ideal = np.exp(law.evidence(masks[allowed])).mean(1)
    maximum = (ideal.max() - blank) / (1 - blank)
    for mode in ("auto", "gap", "envelope"):
        feedback = list(
            Planner(law, caps, engine=mode).trace(limit=100000, precision=0, record=range(16))
        )
        assert np.all(np.diff([r.low for r in feedback]) >= -1e-14)
        assert np.all(np.diff([r.high for r in feedback]) <= 1e-13)
        for r in feedback:
            assert r.low <= maximum + 1e-13 and maximum <= r.high + 1e-13
            assert np.all(r.views[:-1] <= r.views[1:]) and np.all(r.views @ cost <= caps)
            check = (np.exp(law.evidence(r.views)).mean() - blank) / (1 - blank)
            assert abs(check - r.low) < 1e-13
        assert feedback[-1].regret < 1e-13 and abs(feedback[-1].low - maximum) < 1e-13


@pytest.mark.parametrize("seed", range(47))
def test_reverse_protection_bound(seed):
    g = np.random.default_rng(seed)
    n = g.integers(10, 81)
    p = g.uniform(1e-4, 0.3, n)
    q = g.uniform(p, 0.999, n)
    cost = g.integers(1, 24, n)
    law = Requirements(p, q, cost)
    caps = [16, 64, 200]
    independent = law.best(caps)
    reverse = law.nested(caps, reverse=True)
    assert np.all(reverse.log_mass[:-1] >= independent.log_mass[:-1] + reverse.log_mass[1:] - 1e-12)
    z = plan(p, q, cost, caps, limit=15, precision=0.001)
    assert np.all(z.views[:-1] <= z.views[1:])
    assert np.exp(law.evidence(z.views)).mean() >= np.exp(reverse.log_mass).mean() - 1e-13
    assert z.regret <= 0.001 or z.popped == 15


def test_new_conflict_search_can_reverse_the_naive_decision():
    p = [0.999, 0.001]
    law = Requirements(p, p, [2, 1])
    path = plan(p, p, [2, 1], [1, 2], precision=0)
    assert path.views.tolist() == [[False, False], [True, False]]
    assert law.nested([1, 2]).shown.tolist() == [[False, True], [False, True]]
    assert path.regret == 0


def test_boundary_cases():
    law = Requirements([0, 0], [0.7, 0.3], [1, 2])
    s = Planner(law, [0, 1, 2])
    assert next(s.trace()).low == 0
    with pytest.raises(ValueError):
        next(s.trace())
    with pytest.raises(ValueError):
        Planner(law, [2, 1])
    with pytest.raises(ValueError):
        Planner(law, [2, 3], engine="add")
    with pytest.raises(ValueError):
        plan([0.4], [0.4], [1], [1], limit=-1)
