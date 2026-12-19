from itertools import combinations

import numpy as np
import pytest
from rapidfuzz.distance import LCSseq

from src.headline import Evidence
from src.position import candidates, ceiling, interweave, text, words


@pytest.mark.parametrize("seed", range(96))
def test_exhaustive(seed):
    rng = np.random.default_rng(seed)
    a, b, y = [tuple(rng.integers(0, 4, rng.integers(0, k)).tolist()) for k in (6, 7, 10)]
    best = 0
    for where in combinations(range(len(a) + len(b)), len(a)):
        x, u = iter(a), iter(b)
        merged = [next(x) if i in where else next(u) for i in range(len(a) + len(b))]
        best = max(best, LCSseq.similarity(merged, y))
    assert interweave(a, b, y) == best


def test_limits():
    h = Evidence.from_text("A red fox sat near the river at midnight.", [3, 3, 3], "An owl slept.")
    ids = [0, 1, 2, 6, 7, 8]
    target = "A red fox an owl slept river at midnight."
    at, limits = ceiling(h, ids, target)
    assert limits["gap"] == 1 and at[0] < 1
    assert candidates(h, ids, target)["proxy"] == 1
    assert words(h.excerpts(ids), text(h.title), 1) == text(target)
    with pytest.raises(ValueError):
        words([], text(h.title), -1)
    assert ceiling(h, [], target)[1]["weave"] == 0.5
