from collections import defaultdict

import numpy as np
import pytest

from src.jute import POLICIES, K, Sweep
from src.jute_grade import bounds, one
from src.oregano_field import Law


def test_exterior_partial_annotation():
    rng = np.random.default_rng(5011)
    n = 6
    for _ in range(8):
        limit = rng.integers(1, 18, n)
        law = Law(
            2 * np.arange(n),
            limit,
            np.ones((n, 2), bool),
            np.array([0, n]),
            rng.integers(-20, 11, (n, 4)) / 8,
            rng.integers(-4, 6, (1, 7)) / 2,
        )

        def walk(a, limit=limit, law=law):
            yield ()
            for j in range(a, n):
                for b in range(j, n):
                    if limit[j : b + 1].sum() <= law.limit:
                        for suffix in walk(b + 1):
                            yield ((j, b), *suffix)

        best = defaultdict(lambda: -np.inf)
        all_cases = []
        for path in walk(0):
            if path:
                key = path[0][0], path[-1][1], len(path)
                unit, total, _ = law.score(0, path)
                best[key] = max(best[key], total)
                all_cases.append((key, unit, total))
        assert len(best) > 20
        for key, unit, total in all_cases:
            assert bounds(law, 0, unit) == (total, best[key])


@pytest.mark.parametrize("kind", POLICIES)
def test_one(kind):
    rng = np.random.default_rng(227)
    scores = rng.integers(-300, 101, (26, K))
    key = np.stack([rng.permutation(K) for _ in scores])
    y = rng.integers(0, 2, (26, K, 8), dtype="i1").astype(bool)
    z, val, new = one(scores, key, kind, y)
    cfg = Sweep.make(scores, key, kind)
    ix = cfg.candidates()
    totals = [(y[:, :, 0] & cfg.active(t)).sum() for t in ix]
    assert z["deployed_literal"] == z["global_literal"] == max(totals)
    assert np.array_equal(new[:, 0], val[:, 1, 0])
    assert (val[:, 3] >= val[:, 1]).all()
    z2, _, _ = one(scores, key, kind, y, 0)
    assert z2["deployed_changed_count"] == 0 and z2["deployed_literal"] == z2["original_literal"]
