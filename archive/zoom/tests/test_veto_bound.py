from itertools import product

import numpy as np
import pytest
from test_veto import make

from src.veto import RATIOS, certificate, inspect
from src.veto_bound import minimum


@pytest.mark.parametrize("name", ["score", "address", "p90", "two_thirds", "half"])
def test_hindsight_is_a_minimum_for_its_returned_view(name):
    rng = np.random.default_rng(87322)
    rate = RATIOS.get(name)
    for _ in range(24):
        x, z = make(rng, 11, (2, 4, 8), k=5)
        bill = rng.integers(1, 20, len(z))
        route = inspect(x, z.__getitem__, name)
        u = minimum(x, z, bill, route, rate)
        valid = []
        for m in product([0, 1], repeat=5):
            item = x.new()
            for j in np.flatnonzero(m):
                item.reveal(j, z[j].spans, z[j].weight)
            test = certificate(item, rate, route.result.x if rate else None)
            if test.finished:
                if not rate:
                    assert test.position.same(route.result)
                valid.append(set(np.flatnonzero(m)))

        def cost(items, bill=bill):
            return bill[list(items)].sum()

        assert set(u.best) in valid and cost(u.best) == min(map(cost, valid))
        assert set(u.compulsory) == set.intersection(*valid)
        assert not any(t < set(u.shortened) for t in valid)
