from itertools import combinations, product

import numpy as np
import pytest

from src.rank_motion import crossings, mask_for, observed


def brute(x, s):
    t = {0.0, 1.0}
    m = len(x)
    for i, j in combinations(range(m), 2):
        if s[i] != s[j]:
            y = (x[i] - x[j]) / (s[j] - s[i])
            if 0.0 < y < 1.0:
                t.add(y)

    def mark(u):
        z = x + s * u
        rank = np.argsort(np.argsort(-z, kind="stable"))
        return np.arange(m)[None] >= rank[:, None]

    t = sorted(t)
    integral = sum((v - u) * mark(0.5 * (u + v)) for u, v in zip(t[:-1], t[1:], strict=True))
    return np.stack([mark(0.0), integral, mark(1.0)], axis=1)


@pytest.mark.parametrize("seed", range(142))
def test_laws(seed):
    rng = np.random.default_rng(seed)
    m = rng.integers(1, 6)
    b = rng.integers(1, 4)
    if seed % 2:
        t = rng.integers(0, 5, (m, b))
        s = rng.integers(-4, 5, m)
    else:
        t = rng.normal(size=(m, b))
        s = rng.normal(size=m)
    p = rng.integers(0, 5, (m, b))
    p[:, 0] += 1
    w = p / p.sum(1, keepdims=True)
    v, n = crossings(t[None], w[None], s[None])
    assert n[0, 0] == (p > 0).sum() and n[0, 1] % 2 == 0
    base = np.zeros((m, 3, m))
    for sample in product(range(b), repeat=m):
        ix = np.arange(m), sample
        base += np.prod(w[ix]) * brute(t[ix], s)
    np.testing.assert_allclose(v[0], base, rtol=0.0, atol=2e-12)
    start, _ = crossings(t[None], w[None], s[None], False)
    np.testing.assert_allclose(start, v[:, :, :1], atol=1.0e-13)


@pytest.mark.parametrize("seed", range(137))
def test_budget(seed):
    rng = np.random.default_rng(seed)
    n, m = 3, 4
    first = rng.integers(m, size=n)
    weight = rng.integers(0, 5, (n, m))
    minimum = rng.integers(1, 4)
    cap = float(rng.choice(np.arange(2 * minimum, 9) * 0.5))
    answer = mask_for(weight, first, cap, [np.arange(n)], minimum)
    mandatory = np.eye(m, dtype=bool)[first]
    assert (answer.sum(1) >= minimum).all() and answer[mandatory].all()
    assert answer.sum() == int(n * cap)
    best = 0.0
    for extra in combinations(np.flatnonzero(~mandatory), int(n * cap) - n):
        chosen = mandatory.copy()
        chosen.ravel()[list(extra)] = True
        if (chosen.sum(1) >= minimum).all():
            best = max(best, weight[chosen].sum())
    assert weight[answer].sum() == best


def test_identical_and_bad():
    t = np.zeros((2, 8))
    x, _ = observed(t, t)
    np.testing.assert_array_equal(x[1, :, 1, :], np.triu(np.ones((8, 8))))
    with pytest.raises(ValueError):
        crossings(t[:, :, None], t[:, :, None], t)
    with pytest.raises(ValueError):
        mask_for(t, np.array([1, 1]), 1.5, [np.array([0])])
