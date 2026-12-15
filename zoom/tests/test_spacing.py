from itertools import combinations

import numpy as np
import pytest

from src.spacing import select, sufficient


def brute(x, y, k, w):
    candidates = []
    for ids in combinations(range(len(x)), k):
        a = tuple(sorted(x[list(ids)]))
        if (np.diff(a) >= w).all():
            candidates.append((y[list(ids)].sum(), a))
    return min(candidates, key=lambda u: (-u[0], u[1]), default=None)


@pytest.mark.parametrize("k", [1, 2, 3, 4])
@pytest.mark.parametrize("width", [1, 2, 5])
def test_sufficient(k, width):
    rng = np.random.default_rng(551 + k)
    for count in (1, 5, 10, 14):
        x = rng.choice(40, size=count, replace=False)
        for y in [np.zeros(count), rng.integers(0, 5, count), rng.random(count)]:
            true = brute(x, y, k, width)
            for tag in ("fixed", "adaptive", "all"):
                if true is None:
                    with pytest.raises(ValueError):
                        select(x, y, k, width, tag)
                else:
                    p = select(x, y, k, width, tag)
                    assert p.value == pytest.approx(true[0])
                    assert p.locations == true[1]
                    if tag != "all":
                        assert p.exposed <= sufficient(k, width)


def test_tight_for_eight():
    x = np.arange(64)
    y = np.full(64, 2.0)
    y[4:63:9] = 25
    y[-1] = 1.0
    p = select(x, y, 8, 5)
    assert 63 in p.locations and p.exposed == 64
    assert p.value == 176


def test_reject_duplicates():
    with pytest.raises(ValueError):
        select([1, 2, 2], [4.0, 3.0, 1.0], 1, 1)
