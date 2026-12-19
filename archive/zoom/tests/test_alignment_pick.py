import itertools

import numpy as np
import pytest

from src.alignment import conservative, integrate, ragged, scores, truth
from src.alignment_pick import best


@pytest.mark.parametrize("seed", range(217))
@pytest.mark.parametrize("additive", [True, False])
def test_exact_budget(seed, additive):
    r = np.random.default_rng(seed)
    n = int(r.integers(3, 10))
    k = int(r.choice([1, 2, 4, 8, 16, 32]))
    s = int(r.integers(5, 100))
    size = r.integers(1, 19, n)
    tokens = r.integers(0, 24, n)
    mark = r.choice([-1, 0, 1], p=(0.12, 0.73, 0.15), size=n)
    required = np.flatnonzero(mark == 1)
    allowed = np.flatnonzero(mark >= 0)
    cap = int(size[required].sum() + r.integers(0, 30))
    if seed % 2:
        h = truth([r.integers(0, 10, a) for a in tokens], r.integers(0, 10, s), k)
    else:
        t = np.triu(r.random((n, k, k)), 1)
        h = conservative(r.random((n, k)), t / (0.5 + t.sum(2, keepdims=True)))
    z = integrate(h)
    options = []
    for flags in itertools.product((0, 1), repeat=n):
        a = np.flatnonzero(flags)
        if size[a].sum() <= cap and set(required) <= set(a) <= set(allowed):
            options.append(tuple(a.tolist()))
    if additive:
        counts = [sum(z[i, 0, -1] for i in o) for o in options]
    else:
        counts = scores(z, *ragged(options))
    ok = np.array(
        [2 * f / (s + tokens[list(o)].sum()) for f, o in zip(counts, options, strict=True)]
    )
    for mode in [False, True]:
        result = best(z, size, tokens, cap, s, required, allowed, additive, mode)
        assert result.sites in options
        assert result.words == size[list(result.sites)].sum()
        assert abs(result.score - ok.max()) < 1.0e-9
        assert abs(result.score - ok[options.index(result.sites)]) < 1.0e-9
        assert 0 <= result.slack < 1.0e-9


def test_wrong():
    t = np.zeros((3, 4, 4))
    t[0, 0, 3] = 2.0
    with pytest.raises(ValueError):
        best(t, [1] * 3, [1] * 3, 4, 4, monotone=True)
    with pytest.raises(ValueError):
        best(t, [1] * 3, [1] * 3, 0, 4, [2])
    with pytest.raises(ValueError):
        best(t, [1] * 3, [1] * 3, 4, 4, [2], [0])
